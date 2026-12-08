# Environment of the portable PASC27 runs: edit the first block, and `source env.sh` before every step.
# The assumptions are Slurm (srun starts one process per GPU, and every process of a node sees all GPUs of the node)
# and a Python environment with the packages of requirements.txt.

# ---- edit -----------------------------------------------------------------------------------------------------------
export PASC27_WORK=${PASC27_WORK:-/path/to/a/shared/filesystem/pasc27}   # about 100 GB: dataset, graphs, outputs
export PASC27_GPUS_PER_NODE=${PASC27_GPUS_PER_NODE:-4}                   # GPUs per node; all visible to every task of the node
export PASC27_WORKERS=${PASC27_WORKERS:-16}                              # data-loader processes per GPU (CPU cores per task - 2 or less)
export PASC27_STAGE_DIR=${PASC27_STAGE_DIR:-}                            # node-local directory (e.g. /tmp) to copy the 4 GB graph to; empty = read it from PASC27_WORK
export PASC27_SRUN_ARGS=${PASC27_SRUN_ARGS:-}                            # extra srun options of the training step, e.g. "--gpu-bind=none --cpus-per-task=18"
# activate your Python environment here (with a C compiler: Triton compiles its kernels at the first step), e.g.:
#   module load <compiler> <cuda> <python>; source /path/to/venv/bin/activate
# ---------------------------------------------------------------------------------------------------------------------

PASC27_PORTABLE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PASC27_PORTABLE
export PASC27_KIT=$(dirname "${PASC27_PORTABLE}")          # .../pasc27
export PASC27_SRC=$(dirname "${PASC27_KIT}")               # the checkout

# Problem size. PASC27_SMOKE=1 selects a reduced configuration for a test of the set-up on 4 GPUs: the same code path
# (partitions, halo exchange, redistribution, chunks, checkpointing, precision) on grids about 60 times smaller and
# with a quarter of the channels. Its files live in ${PASC27_WORK}/smoke, apart from those of the benchmark.
export PASC27_SMOKE=${PASC27_SMOKE:-0}
if [[ "${PASC27_SMOKE}" == 1 ]]; then
    export PASC27_DATA_N=320 PASC27_HIDDEN_N=96 PASC27_CHANNELS=512     # 421,120 grid points, 40,320 hidden nodes
    _pasc27_base=${PASC27_WORK}/smoke
else
    export PASC27_DATA_N=2560 PASC27_HIDDEN_N=800 PASC27_CHANNELS=2048  # 26,306,560 grid points, 2,588,800 hidden nodes
    _pasc27_base=${PASC27_WORK}
fi
export PASC27_NAME=o${PASC27_HIDDEN_N}_k17                 # prefix of the graph files
# derived from PASC27_WORK and PASC27_SMOKE every time this file is sourced
export PASC27_DATASET=${_pasc27_base}/pasc27-o${PASC27_DATA_N}-synthetic.zarr
export PASC27_BASE_GRAPHS=${_pasc27_base}/graphs
export PASC27_GRAPHS=${_pasc27_base}/graphs
export PASC27_OUT=${_pasc27_base}/out
unset _pasc27_base
# the anemoi packages of this checkout
export PYTHONPATH="${PASC27_SRC}/models/src:${PASC27_SRC}/training/src:${PASC27_SRC}/graphs/src${PYTHONPATH:+:${PYTHONPATH}}"
# read by config/system/hardware/slurm.yaml
export SLURM_GPUS_PER_NODE=${PASC27_GPUS_PER_NODE}
# Every process addresses the GPU of its local rank, so it must see all GPUs of its node. Where Slurm binds one GPU to
# each task it overrides this variable: switch the binding off with PASC27_SRUN_ARGS (run_scaling.sh checks it).
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((PASC27_GPUS_PER_NODE - 1)))
