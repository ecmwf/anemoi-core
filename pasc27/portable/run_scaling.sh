#!/bin/bash
# One group size of the strong-scaling series of the PASC27 paper: the 4 km benchmark (O2560 data grid, O800 hidden
# grid, 2,048 channels, 983 M parameters), one sample per step on one model group of G GPUs. Runs the requested
# variants back to back in one allocation, with the settings of the paper's runs. With PASC27_SMOKE=1 in the
# environment the same runs use the reduced configuration of env.sh (a test of the set-up, e.g. G = 4, 40 steps).
#
# usage (inside a Slurm allocation of G / GPUs-per-node whole nodes, one task per GPU), e.g. for 128 GPUs on 4-GPU nodes:
#   sbatch --nodes=32 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=<cores per GPU> --exclusive --time=01:00:00 \
#          run_scaling.sh 128 "eq bands"
#   arguments: G  [variants, default "eq"]  [steps, default 300]
# variants: eq          equal-area (EQ) regions with redistribution of the sample   (the main series)
#           bands       latitude bands
#           eq-noop     EQ regions without the gradient reduction (timing reference only, the model does not train)
#           bands-a2a   latitude bands with the halo exchanged by an all-to-all over the group
# Every GPU of a node must be visible to every task of that node (no per-task GPU binding); a check before the first
# run stops the job if that is not so. PASC27_SRUN_ARGS holds extra srun options of the training step, e.g.
# "--gpu-bind=none" or "--cpus-per-task=<n>" (srun does not inherit --cpus-per-task from sbatch).
# Submit with sbatch: under salloc the job name is "bash" or "interactive" and PyTorch Lightning then ignores Slurm.
# Outputs: ${PASC27_OUT}/logs/<variant>-g<G>-<rank>.log, one "[steptime]" line per step and rank; collect.py reads them.
# Every run ends with a line "=== <run>: PASS ..." or "=== <run>: FAIL ..."; the exit status is 0 only if all passed.
set -uo pipefail
here=${PASC27_PORTABLE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
[[ -f "${here}/env.sh" ]] || { echo "env.sh not found: export PASC27_PORTABLE=<checkout>/pasc27/portable before sbatch" >&2; exit 2; }
set +u; source "${here}/env.sh"; set -u
g=${1:?GPUs per model group}
variants=${2:-eq}
steps=${3:-300}
gpn=${PASC27_GPUS_PER_NODE}
(( g % gpn == 0 )) || { echo "G=${g} is not a multiple of ${gpn} GPUs per node" >&2; exit 2; }
nodes=$((g / gpn))
mkdir -p "${PASC27_OUT}"/{logs,probe,hydra,traces}
cd "${PASC27_KIT}"   # hydra reads ./config

export ANEMOI_BASE_SEED=42 HYDRA_FULL_ERROR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN ANEMOI_GC_MODE=freeze
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/triton_cache_${USER}}
export MASTER_ADDR=${MASTER_ADDR:-$(hostname -i | awk '{print $1}')}   # the batch script runs on the node of rank 0
cb=anemoi.training.diagnostics.callbacks
echo "pasc27 portable: G=${g} on ${nodes} nodes x ${gpn} GPUs, variants [${variants}], ${steps} steps, O${PASC27_DATA_N} data grid, O${PASC27_HIDDEN_N} hidden grid, ${PASC27_CHANNELS} channels"
echo "source ${PASC27_SRC} @ $(git -C "${PASC27_SRC}" rev-parse HEAD 2> /dev/null)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', '.'.join(map(str, torch.cuda.nccl.version())))" || exit 3
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
sargs=${PASC27_SRUN_ARGS:-}

# Check of the launch, with the task layout of the runs: every task must see all GPUs of its node and import Triton
# (without Triton the model falls back to a slower attention backend and the times would mean nothing).
# shellcheck disable=SC2086
pre=$(srun --nodes="${nodes}" --ntasks="${g}" --ntasks-per-node="${gpn}" ${sargs} python -c "
import os, torch, triton
print('preflight', torch.cuda.device_count(), len(os.sched_getaffinity(0)))" 2>&1)
ok=$(grep -c "^preflight" <<< "${pre}")
min_gpus=$(awk '/^preflight/ { if (m == "" || $2 < m) m = $2 } END { print m + 0 }' <<< "${pre}")
min_cores=$(awk '/^preflight/ { if (m == "" || $3 < m) m = $3 } END { print m + 0 }' <<< "${pre}")
if (( ok != g )); then
    grep -v "^preflight" <<< "${pre}" | tail -20
    echo "=== launch check: FAIL: ${ok} of ${g} tasks imported torch and triton (see the error above)" >&2
    exit 3
elif (( min_gpus < gpn )); then
    echo "=== launch check: FAIL: a task sees ${min_gpus} GPUs, it needs the ${gpn} of its node." >&2
    echo "    If Slurm binds one GPU per task here, set PASC27_SRUN_ARGS=\"--gpu-bind=none\" (or your site's equivalent)." >&2
    exit 3
fi
echo "launch check: ${g} tasks, ${min_gpus} GPUs visible per task, at least ${min_cores} CPU cores per task"
(( min_cores > PASC27_WORKERS )) || echo "WARNING: a task has ${min_cores} CPU cores for ${PASC27_WORKERS} data-loader processes;" \
    "pass --cpus-per-task through PASC27_SRUN_ARGS or lower PASC27_WORKERS (the data loading may slow the steps down)"

status=0
i=0
for v in ${variants}; do
    i=$((i + 1))
    run="${v}-g${g}"
    envs=()
    case "${v}" in
        eq | eq-noop) graph="${PASC27_GRAPHS}/${PASC27_NAME}_eq${g}.pt"; envs+=("ANEMOI_GRID_PERM=${PASC27_GRAPHS}/${PASC27_NAME}_eq${g}.data_perm.npy") ;;
        bands | bands-a2a) graph="${PASC27_BASE_GRAPHS}/${PASC27_NAME}.pt" ;;
        *) echo "=== ${run}: FAIL: unknown variant ${v}"; status=2; continue ;;
    esac
    [[ "${v}" == *-noop ]] && envs+=("ANEMOI_DDP_COMM_HOOK=noop")
    [[ "${v}" == *-a2a ]] && envs+=("ANEMOI_HALO_COMM=a2a")
    [[ -r "${graph}" ]] || { echo "=== ${run}: FAIL: ${graph} missing (build_all.sh ${g})"; status=2; continue; }
    if [[ -n "${PASC27_STAGE_DIR}" ]]; then
        # every rank reads the 4 GB graph at start-up: one copy per node on a node-local directory.
        # The copies are left in place and reused; remove them yourself after the series.
        local_graph="${PASC27_STAGE_DIR}/pasc27-$(basename "${graph}")"
        srun --nodes="${nodes}" --ntasks="${nodes}" --ntasks-per-node=1 \
            bash -c '[[ -s "$2" ]] || { cp "$1" "$2.tmp.$$" && mv "$2.tmp.$$" "$2"; }' _ "${graph}" "${local_graph}" \
            || { echo "=== ${run}: FAIL: could not copy ${graph} to ${local_graph} on every node"; status=4; continue; }
        graph=${local_graph}
    fi
    callbacks="{_target_:${cb}.step_timing.StepTimingLogger},{_target_:${cb}.ddp_probe.DDPProbe},{_target_:${cb}.grad_norm.GradientNormLogger}"
    if [[ "${PASC27_TRACE:-0}" == 1 ]]; then   # profiler traces of two steps after the timed window, on six ranks
        callbacks="${callbacks},{_target_:${cb}.trace.TraceCallback,start_step:$((steps - 30)),num_steps:2,out_dir:${PASC27_OUT}/traces/${run}}"
        envs+=("ANEMOI_TRACE_RANKS=0,$((g / 4 - 1)),$((g / 2 - 1)),$((g / 2)),$((3 * g / 4 - 1)),$((g - 1))")
    fi
    # the configuration of all runs of the paper: bf16 weights and activations with fp32 master weights and fp32
    # gradient reduction, activation checkpointing, encoder/decoder chunks 64/G and 128/G, gradient buckets of 200 MB
    overrides="--config-name=4km_o800 system.input.dataset=${PASC27_DATASET} system.input.graph=${graph} \
system.output.root=${PASC27_OUT}/aifs graph.nodes.hidden.node_builder.npz_file=${PASC27_BASE_GRAPHS}/grid-o${PASC27_HIDDEN_N}.npz \
data.resolution=o${PASC27_DATA_N} model.num_channels=${PASC27_CHANNELS} \
system.hardware.num_gpus_per_model=${g} system.hardware.num_nodes=${nodes} \
model.encoders.0.mapper.num_chunks=$((g > 64 ? 1 : 64 / g)) model.decoders.0.mapper.num_chunks=$((g > 128 ? 1 : 128 / g)) \
model.processor.gradient_checkpointing=True training.precision=bf16-fp32-opt \
dataloader.prefetch_factor=1 dataloader.limit_batches.training=${steps} dataloader.limit_batches.validation=2 \
dataloader.num_workers.training=${PASC27_WORKERS} \
diagnostics.benchmark_profiler.speed.enabled=False diagnostics.benchmark_profiler.memory.enabled=False \
+training.strategy.bucket_cap_mb=200"
    echo "=== ${run}: graph ${graph}, env [${envs[*]:-}], $(date -Is)"
    # shellcheck disable=SC2086
    env "${envs[@]}" MASTER_PORT=$((10000 + (${SLURM_JOB_ID:-0} + 7 * i) % 10000)) ANEMOI_DDP_PROBE_DIR="${PASC27_OUT}/probe/${run}" \
        srun --nodes="${nodes}" --ntasks="${g}" --ntasks-per-node="${gpn}" ${sargs} --kill-on-bad-exit=1 --output="${PASC27_OUT}/logs/${run}-%t.log" \
        python "${PASC27_KIT}/bin/pasc27_train.py" profile ${overrides} ${PASC27_EXTRA:-} "diagnostics.callbacks=[${callbacks}]" \
        hydra.run.dir="${PASC27_OUT}/hydra/${run}" < /dev/null
    rc=$?
    echo "=== ${run}: exit ${rc}, $(date -Is)"
    (( rc == 0 )) || status=${rc}
    # a run has passed if it exited with 0, every rank timed every step and no loss on rank 0 is non-finite
    log0="${PASC27_OUT}/logs/${run}-0.log"
    timed=$(cat "${PASC27_OUT}/logs/${run}"-*.log 2> /dev/null | grep -o "\[steptime\] rank=[0-9]* step=[0-9]* " | sort -u | wc -l)
    loss=$(grep -o "loss_step=[^] ,]*" "${log0}" 2> /dev/null | tail -1 | cut -d= -f2)
    why=""
    (( rc == 0 )) || why+=" exit status ${rc};"
    (( timed == g * steps )) || why+=" ${timed} of $((g * steps)) step timings (ranks x steps);"
    if grep -q -E "loss_step=(nan|inf|-inf)" "${log0}" 2> /dev/null; then
        why+=" NON-FINITE LOSS (the step times of such a run are not valid);"
        status=5
    fi
    [[ -n "${loss}" ]] || why+=" no loss in ${log0};"
    if [[ -z "${why}" ]]; then
        echo "=== ${run}: PASS (${steps} steps on ${g} ranks, last loss ${loss})"
    else
        echo "=== ${run}: FAIL:${why} see ${PASC27_OUT}/logs/${run}-*.log"
        (( status != 0 )) || status=6
    fi
done
python "${here}/collect.py" || true
exit ${status}
