# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps as mpl_colormaps
from matplotlib.colors import BoundaryNorm
from matplotlib.colors import Colormap
from matplotlib.colors import Normalize
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from anemoi.training.diagnostics.evaluation.geospatial.projections import MapProjection
from anemoi.training.diagnostics.evaluation.plotting.sample import single_plot
from anemoi.training.diagnostics.evaluation.plotting.settings import LAYOUT

LOGGER = logging.getLogger(__name__)


def plot_ensemble_sample(
    fig: Figure,
    axs: list[plt.Axes],
    pc_lon: np.ndarray,
    pc_lat: np.ndarray,
    truth: np.ndarray,
    pred_ens: np.ndarray,
    vname: np.ndarray,
    clevels: float,
    ens_dim: int = 0,
    datashader: bool = True,
    precip_and_related_fields: list | None = None,
    cmap: Colormap | None = None,
    error_cmap: Colormap | None = None,
    data_crs: object | None = None,
    marker_size: float | None = None,
) -> None:
    """Use this when plotting ensembles.

    Each member is defined on "flat" (reduced Gaussian) grids.

    Parameters
    ----------
    fig: figure
        Figure object handle
    axs: list[matplotlib.axes]
        List of axis object handles
    pc_lon : np.ndarray
        Projected Longitude coordinates array
    pc_lat : np.ndarray
        Projected Latitude coordinates array
    truth : np.ndarray
        True values
    pred_ens : np.ndarray
        Ensemble array
    vname : np.ndarray
        Variable name
    clevels : float
        Accumulation levels used for precipitation related plots
    ens_dim : int, optional
        Ensemble dimension, by default 0
    datashader : bool, optional
        Datashader plot, by default True
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default []
    cmap : Colormap, optional
        Colormap for the plot
    error_cmap : Colormap, optional
        Colormap for the error plot
    data_crs : object, optional
        Cartopy CRS describing the coordinate system of lon/lat, by default None
    marker_size : float, optional
        Scatter marker area in points squared. By default (None) it is sized from the axes area per
        point (see :func:`single_plot`). Sparse observation panels use a fixed value so scattered
        points stay visible.

    Returns
    -------
        None
    """
    precip_and_related_fields = precip_and_related_fields if precip_and_related_fields is not None else []
    if vname in precip_and_related_fields:
        truth = truth * 1000.0
        pred_ens = pred_ens * 1000.0
        norm = BoundaryNorm(clevels, len(clevels) + 1)
    else:
        combined_data = np.concatenate((truth.flatten(), pred_ens.flatten()))
        norm = Normalize(vmin=np.nanmin(combined_data), vmax=np.nanmax(combined_data))

    if len(pred_ens.shape) == 2:
        nens = pred_ens.shape[ens_dim]
        ens_mean, ens_sd = pred_ens.mean(axis=ens_dim), pred_ens.std(axis=ens_dim)
    else:
        nens = 1
        ens_mean = pred_ens
        ens_sd = np.zeros(pred_ens.shape)

    single_plot(
        fig,
        axs[0],
        pc_lon,
        pc_lat,
        truth,
        cmap=cmap,
        norm=norm,
        title=f"{vname} target",
        datashader=datashader,
        data_crs=data_crs,
        marker_size=marker_size,
    )
    single_plot(
        fig,
        axs[1],
        pc_lon,
        pc_lat,
        ens_mean,
        cmap=cmap,
        norm=norm,
        title=f"{vname} pred mean",
        datashader=datashader,
        data_crs=data_crs,
        marker_size=marker_size,
    )
    single_plot(
        fig,
        axs[2],
        pc_lon,
        pc_lat,
        ens_mean - truth,
        cmap=error_cmap,
        norm=TwoSlopeNorm(vcenter=0.0),
        title=f"{vname} ens mean err",
        datashader=datashader,
        data_crs=data_crs,
        marker_size=marker_size,
    )
    single_plot(
        fig,
        axs[3],
        pc_lon,
        pc_lat,
        ens_sd,
        title=f"{vname} ens sd",
        datashader=datashader,
        data_crs=data_crs,
        marker_size=marker_size,
    )

    for i_ens in range(nens):
        single_plot(
            fig,
            axs[i_ens + 4],
            pc_lon,
            pc_lat,
            np.take(pred_ens, i_ens, axis=ens_dim) - ens_mean,
            cmap=error_cmap,
            norm=TwoSlopeNorm(vcenter=0.0),
            title=f"{vname}_{i_ens + 1} - mean",
            datashader=datashader,
            data_crs=data_crs,
            marker_size=marker_size,
        )


def plot_predicted_ensemble(
    parameters: dict[int, str],
    latlons: np.ndarray,
    clevels: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    datashader: bool = True,
    precip_and_related_fields: list | None = None,
    colormaps: dict[str, Colormap] | None = None,
    projection_kind: str = "equirectangular",
    sparse: bool = False,
    output_latlons: np.ndarray | None = None,
) -> Figure:
    """Plots data for one ensemble member.

    Parameters
    ----------
    parameters : Dict[int, str]
        Dictionary of target variables
    latlons : np.ndarray
        Latitudes and longitudes
    clevels : float
        Accumulation levels used for precipitation related plots
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    datashader : bool, optional
        Datashader plot, by default True
    precip_and_related_fields : list, optional
        List of precipitation-like variables, by default None
    colormaps : dict[str, Colormap], optional
        Dictionary of colormaps, by default None
    projection_kind : str, optional
        Map projection kind, by default "equirectangular"
    sparse : bool, optional
        Whether this is a sparse / scattered observation dataset, by default False.
        Sparse panels are drawn at ``output_latlons`` with larger scatter markers.
    output_latlons : np.ndarray, optional
        Latitudes and longitudes of the target observations. Required when
        ``sparse=True``, ignored otherwise.

    Returns
    -------
    Figure
        The figure object handle.
    """
    if sparse:
        assert output_latlons is not None, "output_latlons must be provided when sparse=True"
        # Every ensemble panel (target, mean, error, spread, per-member) shows a field
        # defined at the target observation locations, so they all use those coordinates.
        # There is no input panel here, which is the only thing ``latlons`` describes.
        latlons = output_latlons

    nens = y_pred.shape[0] if len(y_pred.shape) == 3 else 1

    # 4 fixed panels per variable row (target, pred mean, ens mean err, ens sd),
    # matching the axes plot_ensemble_sample writes to, plus one panel per member
    n_plots_x, n_plots_y = len(parameters), nens + 4
    LOGGER.debug("n_plots_x = %d, n_plots_y = %d", n_plots_x, n_plots_y)

    plot_kind = "equirectangular" if datashader else projection_kind
    (pc_lon, pc_lat), proj, data_crs = MapProjection.for_plot(latlons, plot_kind)

    figsize = (n_plots_y * 4, n_plots_x * 3)
    subplot_kw = {"projection": proj} if proj is not None else {}
    fig, axs = plt.subplots(n_plots_x, n_plots_y, figsize=figsize, layout=LAYOUT, subplot_kw=subplot_kw)

    colormaps = colormaps if colormaps is not None else {}
    precip_and_related_fields = precip_and_related_fields if precip_and_related_fields is not None else []

    for plot_idx, (variable_idx, value) in enumerate(parameters.items()):
        variable_name = value[0] if isinstance(value, tuple) else value
        yp = y_pred[..., variable_idx].squeeze()
        yt = y_true[..., variable_idx].squeeze()
        _axs = axs[plot_idx, :] if n_plots_x > 1 else axs

        cmap = colormaps["default"].get_cmap() if colormaps.get("default") else mpl_colormaps.get_cmap("viridis")
        error_cmap = colormaps["error"].get_cmap() if colormaps.get("error") else mpl_colormaps.get_cmap("bwr")
        for key in colormaps:
            if key not in ["default", "error"] and variable_name in colormaps[key].variables:
                cmap = colormaps[key].get_cmap()
                break

        plot_ensemble_sample(
            fig=fig,
            axs=_axs,
            pc_lon=pc_lon,
            pc_lat=pc_lat,
            truth=yt,
            pred_ens=yp,
            vname=variable_name,
            clevels=clevels,
            ens_dim=0,
            datashader=datashader,
            precip_and_related_fields=precip_and_related_fields,
            cmap=cmap,
            error_cmap=error_cmap,
            data_crs=data_crs,
            marker_size=2 if sparse else None,
        )

    return fig
