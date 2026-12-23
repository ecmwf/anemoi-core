# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Learning rate of the default scheduler, built from the shipped config."""

from pathlib import Path

import torch
from matplotlib.ticker import FuncFormatter
from hydra.utils import instantiate
from omegaconf import OmegaConf

# ``_style`` sits next to this script; the plot directive runs it from this folder.
from _style import BLUE, GREY, figure

import anemoi.training

CONFIG = Path(anemoi.training.__file__).parent / "config" / "training" / "optimization"
optimization = OmegaConf.load(CONFIG / "default.yaml")
LR = optimization.learning_rate
LR_MIN = optimization.learning_rate_minimum  # passed to the scheduler as lr_min
MAX_STEPS = 150_000  # example training length; the scheduler runs for training.max_steps

cfg = OmegaConf.load(CONFIG / "lr_scheduler" / "cosine_scheduler.yaml")
cfg.t_initial = MAX_STEPS
cfg.lr_min = LR_MIN
optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=LR)
scheduler = instantiate(cfg, optimizer=optimizer)

steps = list(range(0, MAX_STEPS + 1, 250))
lrs = []
for step in steps:
    scheduler.step_update(step)
    lrs.append(optimizer.param_groups[0]["lr"])

fig, ax = figure(6.0, 2.6)
ax.plot(steps, lrs, color=BLUE, linewidth=1.8)
ax.axvline(cfg.warmup_t, color=GREY, linewidth=0.8, linestyle="--")
ax.annotate(
    f"linear warmup over warmup_t = {cfg.warmup_t} steps",
    (cfg.warmup_t, LR * 0.5),
    xytext=(12, 0),
    textcoords="offset points",
    color=GREY,
    arrowprops={"arrowstyle": "->", "color": GREY, "linewidth": 0.8},
)
ax.annotate(
    f"cosine decay to learning_rate_minimum = {LR_MIN:g}",
    (MAX_STEPS * 0.97, LR_MIN),
    xytext=(0.2, 0.12),
    textcoords="axes fraction",
    color=GREY,
    arrowprops={"arrowstyle": "->", "color": GREY, "linewidth": 0.8},
)
ax.set_xlabel("training step")
ax.set_ylabel("learning rate")
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0e}" if y else "0"))
ax.set_title(f"shipped cosine_scheduler.yaml, learning_rate = {LR:g}, training.max_steps = {MAX_STEPS:,}", fontsize=9, color="#555555")
ax.set_xlim(0, MAX_STEPS)
ax.set_ylim(0, LR * 1.1)
