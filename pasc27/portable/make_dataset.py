"""Synthetic training dataset on an octahedral grid, in the layout of the dataset of the PASC27 runs (no input data).

Writes an anemoi-datasets Zarr (version 2 layout): 100 variables on the O<N> grid, 6-hourly dates, 16 chunks along the
grid dimension, blosc/lz4. The variable list, their metadata and their statistics (mean, standard deviation, minimum,
maximum) come from dataset_template.json next to this script; the values are mean + stdev * N(0, 1) per variable,
clipped to [minimum, maximum]. Coordinates come from make_grid.py. The step time of a run does not depend on the
values; the loss does, so losses are not comparable with runs on other data.

Only NDISTINCT dates are generated (10.5 GB each at O2560, random values do not compress); the other dates are
links to them. A run of S steps with B samples per step needs NDATES >= S * B + 8.

usage: python make_dataset.py OUT.zarr [--n 2560] [--ndates 400] [--ndistinct 4] [--link hard|sym|copy] [--seed 2560]
"""
import argparse
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import zarr
from make_grid import octahedral_grid
from numcodecs import Blosc

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=2560)
ap.add_argument("--ndates", type=int, default=400)
ap.add_argument("--ndistinct", type=int, default=4)
ap.add_argument("--link", choices=("hard", "sym", "copy"), default="hard")
ap.add_argument("--seed", type=int, default=2560)
args = ap.parse_args()
NCHUNK = 16

tpl = json.loads((Path(__file__).parent / "dataset_template.json").read_text())
stats = {k: np.asarray(v, dtype="f8") for k, v in tpl.pop("statistics").items()}
variables = tpl["variables"]
nvar = len(variables)
lat, lon = octahedral_grid(args.n)
n = lat.size
assert n % NCHUNK == 0, "the grid size must be divisible by the 16 chunks along the grid"
comp = Blosc(cname="lz4", clevel=5, shuffle=1, blocksize=0)

root = zarr.open(args.out, mode="w")
data = root.create_dataset(
    "data", shape=(args.ndates, nvar, 1, n), chunks=(1, nvar, 1, n // NCHUNK), dtype="<f4", compressor=comp, fill_value=np.nan
)
dates = np.datetime64("2020-01-01T00:00:00", "s") + np.arange(args.ndates) * np.timedelta64(6 * 3600, "s")
root.create_dataset("dates", data=dates, chunks=(args.ndates,), compressor=comp)
root.create_dataset("latitudes", data=lat, chunks=(max(n // 128, 1),), compressor=comp)
root.create_dataset("longitudes", data=lon, chunks=(max(n // 128, 1),), compressor=comp)
for k, v in stats.items():
    root.create_dataset(k, data=v, chunks=(nvar,), compressor=comp)

description = (
    f"Synthetic O{args.n} dataset in the layout of the PASC27 4 km benchmark: {nvar} variables, {NCHUNK} chunks along "
    "the grid, random values. For timing and memory measurements only."
)
attrs = dict(tpl)
attrs.update(
    attribution="synthetic",
    licence="CC-BY-4.0",
    description=description,
    resolution=f"O{args.n}",
    field_shape=[n],
    start_date=str(dates[0]),
    end_date=str(dates[-1]),
    statistics_start_date=str(dates[0]),
    statistics_end_date=str(dates[-1]),
    uuid=str(uuid.uuid4()),
    total_number_of_files=0,
    total_size=0,
    recipe={"description": description, "generator": "pasc27/portable/make_dataset.py", "seed": args.seed},
)
root.attrs.update(attrs)

rng = np.random.default_rng(args.seed)
mean, std, lo, hi = (stats[k].astype("f4")[:, None] for k in ("mean", "stdev", "minimum", "maximum"))
t0 = time.time()
for d in range(min(args.ndistinct, args.ndates)):
    for c in range(NCHUNK):
        sl = slice(c * (n // NCHUNK), (c + 1) * (n // NCHUNK))
        data[d, :, 0, sl] = np.clip(mean + std * rng.standard_normal((nvar, n // NCHUNK), dtype="f4"), lo, hi)
    print(f"date {d} written, {time.time() - t0:.0f} s", flush=True)
for d in range(args.ndistinct, args.ndates):
    for c in range(NCHUNK):
        src, dst = f"{args.out}/data/{d % args.ndistinct}.0.0.{c}", f"{args.out}/data/{d}.0.0.{c}"
        if args.link == "hard":
            os.link(src, dst)
        elif args.link == "sym":
            os.symlink(os.path.basename(src), dst)
        else:
            shutil.copyfile(src, dst)
print("done", args.out, data.shape, "chunks", data.chunks, f"{time.time() - t0:.0f} s")
