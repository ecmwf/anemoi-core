# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Noise levels of the default EDM sampling schedule (Karras et al., 2022)."""


# ``_style`` sits next to this script; the plot directive runs it from this folder.
from _style import BLUE, GREY, figure

from anemoi.models.transport.schedules import KarrasSigmaSchedule

# The documented ``model.model.transport.inference_defaults.sampling_schedule``.
SIGMA_MAX, SIGMA_MIN, RHO, NUM_STEPS = 100.0, 0.02, 7.0, 50

fig, ax = figure(6.0, 2.6)
for rho, colour, style in ((RHO, BLUE, "-"), (1.0, GREY, "--")):
    sigmas = KarrasSigmaSchedule(sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, num_steps=NUM_STEPS, rho=rho).get_schedule()
    sigmas = sigmas[sigmas > 0].double().cpu().numpy()
    label = f"rho = {rho:g}" + (" (default)" if rho == RHO else "")
    ax.plot(range(len(sigmas)), sigmas, style, color=colour, marker="o", markersize=2.5, linewidth=1.4, label=label)
ax.set_yscale("log")
ax.set_xlabel("sampling step")
ax.set_ylabel("noise level sigma")
ax.legend(loc="upper right", fontsize=8)
