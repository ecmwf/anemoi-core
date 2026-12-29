# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Shared look for the documentation plots (matches the graphviz diagrams)."""

import matplotlib.pyplot as plt

BLUE = "#4a78a8"
RED = "#c0504d"
GOLD = "#c9a227"
GREEN = "#4f8a4f"
GREY = "#777777"


def figure(width: float = 6.0, height: float = 2.8) -> tuple:
    """Return a figure and axes with the documentation style applied."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.edgecolor": "#999999",
            "axes.labelcolor": "#333333",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
        },
    )
    fig, ax = plt.subplots(figsize=(width, height))
    return fig, ax
