"""Step times of the portable runs, with the definitions of the paper (Section 4).

usage: python collect.py [OUT_DIR, default $PASC27_OUT]      reads OUT_DIR/logs/<variant>-g<G>-<rank>.log
       writes OUT_DIR/portable_results.json and prints a table

step     time of a step on its slowest rank: max over ranks of (end - start), in ms; it excludes the wait for the next
         sample. Mean, median and 5th/95th percentile over steps 100-269 (a run of 300 steps). A run with fewer than
         270 steps (a test) is reported over its second half and marked "short run"; such a number is not a result.
period   time from the end of one step to the end of the next on the slowest rank (step + wait for data)
fwd,bwd  median over the window of the median over ranks of (forward end - start) and (end - backward start)
peak     largest peak of allocated GPU memory over the ranks, GB (1e9 bytes)
eff.     parallel efficiency relative to the smallest group size of the same variant
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PASC27_OUT", ".")
STEP = re.compile(
    r"\[steptime\] rank=(\d+) step=(\d+) start=([\d.]+) backward=([\d.]+) end=([\d.]+) data_wait=([\d.na]+) fwd_end=([\d.na]+)"
)
PEAK = re.compile(r"\[steptime\] rank=(\d+) peak_alloc_mib=([\d.]+) peak_reserved_mib=([\d.]+)")
LOSS = re.compile(r"train_multi_dataset_loss_step=(nan|inf|-inf|[\d.e+-]+)")
W0, W1 = 100, 270

runs = collections.defaultdict(list)
for f in glob.glob(f"{out}/logs/*-g*-*.log"):
    m = re.fullmatch(r"(.+)-g(\d+)-(\d+)\.log", os.path.basename(f))
    if m:
        runs[(m[1], int(m[2]))].append(f)

results = []
for (variant, g), files in sorted(runs.items()):
    per_step = collections.defaultdict(dict)
    peak, reserved, losses = [], [], []
    for f in files:
        text = open(f, errors="ignore").read()
        for m in STEP.finditer(text):
            per_step[int(m[2])][int(m[1])] = tuple(float(x) for x in m.groups()[2:])
        for m in PEAK.finditer(text):
            peak.append(float(m[2]))
            reserved.append(float(m[3]))
        if f.endswith("-0.log"):
            losses = LOSS.findall(text)
    complete = [s for s in sorted(per_step) if len(per_step[s]) == g]
    short = len(per_step) < W1
    steps = complete[len(complete) // 2 :] if short else [s for s in complete if W0 <= s < W1]
    rec = {
        "variant": variant,
        "gpus": g,
        "ranks_logged": len(files),
        "steps_logged": len(per_step),
        "window_steps": len(steps),
        "window": [steps[0], steps[-1]] if steps else None,
        "short_run": short,
        "loss_last": losses[-1] if losses else None,
        "finite": not any(x in ("nan", "inf", "-inf") for x in losses),
    }
    if len(steps) >= 2:
        # axes: step, rank, (start, backward, end, data_wait, fwd_end)
        a = np.array([[per_step[s][r] for r in range(g)] for s in steps])
        step = (a[:, :, 2] - a[:, :, 0]).max(axis=1) * 1e3
        period = np.diff(a[:, :, 2].max(axis=1)) * 1e3
        rec.update(
            step_mean=float(step.mean()),
            step_median=float(np.median(step)),
            step_p5=float(np.percentile(step, 5)),
            step_p95=float(np.percentile(step, 95)),
            period_mean=float(period.mean()),
            fwd=float(np.median(np.median(a[:, :, 4] - a[:, :, 0], axis=1)) * 1e3),
            bwd=float(np.median(np.median(a[:, :, 2] - a[:, :, 1], axis=1)) * 1e3),
            data_wait=float(np.nanmean(a[:, :, 3]) * 1e3),
        )
    if peak:
        rec.update(peak_alloc_gb=max(peak) * 2**20 / 1e9, peak_reserved_gb=max(reserved) * 2**20 / 1e9)
    results.append(rec)

base = {}
for r in results:
    if "step_mean" in r and r["finite"] and not r["short_run"]:
        base.setdefault(r["variant"], (r["gpus"], r["step_mean"]))
print(
    f"{'variant':12s} {'GPUs':>5s} {'step ms':>9s} {'median':>8s} {'p5-p95':>13s} {'period':>8s} {'fwd':>6s} {'bwd':>6s} "
    f"{'eff.':>5s} {'peak GB':>8s} {'loss':>8s}  note"
)
for r in results:
    if "step_mean" not in r:
        print(f"{r['variant']:12s} {r['gpus']:5d}  incomplete: {r['ranks_logged']} rank logs, {r['steps_logged']} steps")
        continue
    g0, t0 = base.get(r["variant"], (r["gpus"], r["step_mean"]))
    r["efficiency"] = g0 * t0 / (r["gpus"] * r["step_mean"])
    note = "" if r["finite"] else "NON-FINITE LOSS: not a valid run"
    if r["short_run"]:
        note += f" short run: steps {r['window'][0]}-{r['window'][1]}, not a result"
    elif r["window_steps"] != W1 - W0:
        note += f" window has {r['window_steps']} steps"
    print(
        f"{r['variant']:12s} {r['gpus']:5d} {r['step_mean']:9.1f} {r['step_median']:8.1f} {r['step_p5']:6.0f}-{r['step_p95']:<6.0f} "
        f"{r['period_mean']:8.1f} {r['fwd']:6.0f} {r['bwd']:6.0f} {r['efficiency']:5.2f} "
        f"{r.get('peak_alloc_gb', float('nan')):8.1f} {r['loss_last']!s:>8s}  {note}"
    )
with open(f"{out}/portable_results.json", "w") as fh:
    json.dump(results, fh, indent=1)
print(f"written {out}/portable_results.json")
