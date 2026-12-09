"""Entry point of the PASC27 runs: `anemoi-training` with diagnostics for failures at scale.

Every rank prints one line with its host, Slurm step and process id, so that a failing rank can be mapped to a node.
Python stack traces of all threads are written to the rank's log on fatal signals (segmentation fault, bus error,
abort) and on SIGUSR2 (`scancel --signal=USR2 --full <job>` shows where a run hangs).

    srun ... python pasc27_train.py profile --config-name=... <overrides>

`PASC27_SELFTEST` replaces the training by a failure, to test the failure handling of a launch script on real nodes:
`stall` sleeps for ever; `crash` raises on rank 1 in the first attempt and succeeds in the second; `nan` prints a
progress line with a non-finite loss on rank 0 in the first attempt and then goes on, and succeeds in the second.

`PASC27_PROBE=<module>[,<module>]` installs diagnostic modules of `pasc27/diag/` on every rank before the training;
these modules are not part of this branch.
"""

import faulthandler
import os
import signal
import socket
import sys
import time

rank = int(os.environ.get("SLURM_PROCID", "0"))
attempt = int(os.environ.get("PASC27_ATTEMPT", "1"))
print(
    f"[pasc27] rank={rank} step={os.environ.get('SLURM_JOB_ID', '-')}.{os.environ.get('SLURM_STEP_ID', '-')} "
    f"host={socket.gethostname().split('.')[0]} pid={os.getpid()} attempt={attempt}",
    flush=True,
)
faulthandler.enable(all_threads=True)
faulthandler.register(signal.SIGUSR2, all_threads=True)

selftest = os.environ.get("PASC27_SELFTEST", "")
if selftest == "stall":
    print("[pasc27] selftest: stalling", flush=True)
    while True:
        time.sleep(60)
elif selftest == "crash":
    time.sleep(5)
    if attempt == 1 and rank == 1:
        msg = "[pasc27] selftest: crash of rank 1 in the first attempt"
        raise RuntimeError(msg)
    time.sleep(20)
    print("[pasc27] selftest: done", flush=True)
    sys.exit(0)
elif selftest == "nan":
    if attempt == 1:
        if rank == 0:
            print("Epoch 0:   1%| | 3/300 [00:05<08:00,  0.62it/s, train_multi_dataset_loss_step=nan.0]", flush=True)
        while True:
            time.sleep(60)
    time.sleep(20)
    print("[pasc27] selftest: done", flush=True)
    sys.exit(0)
elif selftest:
    sys.exit(f"unknown PASC27_SELFTEST={selftest}")

# PASC27_PROBE=<module>[,<module>]: diagnostics from pasc27/diag/, installed on every rank before the training (diag/faultprobe.py)
probe = os.environ.get("PASC27_PROBE", "")
if probe:
    import importlib

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "diag"))
    for name in probe.split(","):
        importlib.import_module(name).install()

from anemoi.training.__main__ import main  # noqa: E402

# After the last step the profiler builds an example input at the full size of the grid on every rank, with a new set
# of data-loader processes, even when the model summary that would use it is switched off. At 4 km this can exhaust
# the host memory of a node; the ranks are then killed and the job step never ends. Skip it when it is not used.
from anemoi.training.train.profiler import AnemoiProfiler  # noqa: E402

_example_input = AnemoiProfiler.get_example_input_array


def _example_input_if_used(self: AnemoiProfiler) -> dict:
    if self.config.diagnostics.benchmark_profiler.model_summary.enabled:
        return _example_input(self)
    return {}


AnemoiProfiler.get_example_input_array = _example_input_if_used

sys.argv[0] = "anemoi-training"
main()
