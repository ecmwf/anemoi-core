# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Loss weight per pressure level for the variable-level scalers.

Calls ``get_level_scaling`` of each scaler class with the slope and intercept of the shipped
``pressure_level`` scaler.
"""

from pathlib import Path

from omegaconf import OmegaConf

# ``_style`` sits next to this script; the plot directive runs it from this folder.
from _style import BLUE, GOLD, GREEN, RED, figure

import anemoi.training
from anemoi.training.losses.scalers import LinearVariableLevelScaler
from anemoi.training.losses.scalers import NoVariableLevelScaler
from anemoi.training.losses.scalers import PolynomialVariableLevelScaler
from anemoi.training.losses.scalers import ReluVariableLevelScaler

CONFIG = Path(anemoi.training.__file__).parent / "config" / "training" / "scalers" / "global.yaml"
shipped = OmegaConf.load(CONFIG).datasets.data.pressure_level
SLOPE, Y_INTERCEPT = float(shipped.slope), float(shipped.y_intercept)


def level_weights(cls: type, levels: list[int]) -> list[float]:
    """Weights of ``cls.get_level_scaling``; it needs only the slope and intercept, not the data."""
    scaler = cls.__new__(cls)
    scaler.slope, scaler.y_intercept = SLOPE, Y_INTERCEPT
    return [float(scaler.get_level_scaling(level)) for level in levels]


levels = list(range(50, 1001, 10))
scalers = [
    (ReluVariableLevelScaler, BLUE, "ReluVariableLevelScaler (default)"),
    (LinearVariableLevelScaler, RED, "LinearVariableLevelScaler"),
    (PolynomialVariableLevelScaler, GOLD, "PolynomialVariableLevelScaler"),
    (NoVariableLevelScaler, GREEN, "NoVariableLevelScaler"),
]

fig, ax = figure(5.0, 2.8)
for cls, colour, label in scalers:
    ax.plot(levels, level_weights(cls, levels), color=colour, linewidth=1.8, label=label)
ax.set_xlabel("pressure level (hPa)")
ax.set_ylabel("loss weight")
ax.set_title(f"slope = {SLOPE:g}, y_intercept = {Y_INTERCEPT:g} (shipped pressure_level scaler)", fontsize=9, color="#555555")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
