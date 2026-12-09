# PASC27 benchmark on another system

This folder lets you run the main experiment of the PASC27 paper on model parallelism in Anemoi on a machine other
than JUPITER, without receiving any data: the grid, a synthetic dataset and the graphs are built from the scripts
here. You need this branch, a Python environment, Slurm, and about 100 GB on a shared file system.

**The experiment.** One training sample of a 4 km global weather model (O2560 grid, 26.3 M points, 100 variables) is
divided among the G GPUs of one model group by spatial domain decomposition. The model is a graph transformer with an
O800 hidden grid (2.59 M nodes, 17 neighbours), 2,048 channels, 16 processor layers and 983 M parameters. We measure
the time of a training step for G = 16 ... 512 (strong scaling of one sample).

## 1. Environment

- Python 3.12 with the packages of `requirements.txt` (PyTorch 2.9.0 with CUDA 12.8 and NCCL 2.27.5 on JUPITER; the
  Triton version must be the one that belongs to your PyTorch). The anemoi packages are used from this checkout.
- A C compiler and the Python headers on the compute nodes: Triton compiles its kernels at the first step.
- Slurm: `srun` starts one process per GPU on whole nodes; every GPU of a node is visible to every task of the node.
  Where Slurm binds one GPU to each task by default, set `PASC27_SRUN_ARGS="--gpu-bind=none"` (or your site's
  equivalent) in `env.sh`. `run_scaling.sh` checks this before the first run and stops with a message if it fails.
- Jobs are submitted with `sbatch`, from this folder (`pasc27/portable`); the job output is `slurm-<job id>.out`
  there. Under `salloc` PyTorch Lightning does not recognise Slurm and the launch breaks. Request all the host memory
  of the nodes (`--mem=0` on many systems); JUPITER has about 120 GB per GPU and we have not measured how much less
  would do.
- GPU memory: on GPUs with 96 GB, 16 GPUs are the smallest group that holds a sample (peak 64 GB allocated, 89 GB
  reserved per GPU). With more memory per GPU a smaller group may fit; it has not been tried.

```bash
git clone -b pasc27-portable https://github.com/ecmwf/anemoi-core.git anemoi-core && cd anemoi-core/pasc27/portable
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
$EDITOR env.sh          # the first block, see the table below
source env.sh
```

Nothing in this branch refers to a path, an account or a module of our system. What you set for yours:

| Where | Setting | Meaning |
|---|---|---|
| `env.sh` | `PASC27_WORK` | directory on a shared file system, about 100 GB: dataset, graphs, outputs |
| `env.sh` | `PASC27_GPUS_PER_NODE` | GPUs per node (4 on JUPITER) |
| `env.sh` | `PASC27_WORKERS` | data-loader processes per GPU: the CPU cores per task minus 2, or fewer |
| `env.sh` | `PASC27_STAGE_DIR` | optional node-local directory for the graph (see Notes) |
| `env.sh` | `PASC27_SRUN_ARGS` | optional extra `srun` options of the training step: `--gpu-bind=none`, and `--cpus-per-task=<n>` where `srun` does not take it over from `sbatch` |
| `env.sh` | Python environment | the lines that activate it (modules for compiler, CUDA and Python; virtual environment) |
| `sbatch` command | `--nodes`, `--ntasks-per-node`, `--gres`, `--cpus-per-task`, account, partition, time | one task per GPU on whole nodes; `run_scaling.sh` has no `#SBATCH` lines |

## 2. Test of the set-up (4 GPUs, a few minutes)

Before the benchmark, check the installation and the launch with a reduced configuration. It runs the same code
path (both partitions, halo exchange, redistribution of the sample, chunked encoder and decoder, activation
checkpointing, bf16 with fp32 master weights) on an O320 data grid (421,120 points) and an O96 hidden grid (40,320
nodes) with 512 channels. It needs 4 GPUs, 1 GB of disk and about a minute on one CPU core to build its inputs.

```bash
export PASC27_SMOKE=1 && source env.sh   # the files of the test go to $PASC27_WORK/smoke
./build_all.sh                           # O96 grid, 100 dates of random data, base graph, EQ graph for 4 GPUs
export PASC27_PORTABLE=$PWD              # the batch script finds env.sh through it
sbatch --nodes=1 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=<cores per GPU> --time=00:20:00 \
       run_scaling.sh 4 "eq bands" 40
```

The job output must contain `=== eq-g4: PASS` and `=== bands-g4: PASS` and the job must exit with 0. A run passes
if it exits with 0, every rank has timed every step and no loss is non-finite; otherwise the line says `FAIL` and
why. The step times of this test mean nothing. For the benchmark, `unset PASC27_SMOKE` (or open a new shell) and
`source env.sh` again.

On JUPITER the two runs took five minutes together (3 minutes for the first, which compiles the kernels), with
about 0.67 s per step and a peak of 2.4 GB of GPU memory per GPU.

The group size must be a multiple of `PASC27_GPUS_PER_NODE`. On nodes with more than 4 GPUs, either use 4 of them
(`export PASC27_GPUS_PER_NODE=4` for this job, with `--ntasks-per-node=4 --gres=gpu:4`), or test with a whole node of
N GPUs: `./build_all.sh N` and `run_scaling.sh N "eq bands" 40` with `--ntasks-per-node=N --gres=gpu:N`. If your
`sbatch` does not pass the environment on to the job, add `--export=ALL`.

## 3. Build the inputs (CPU only, once)

```bash
./build_all.sh                      # group sizes 16 32 64 128 256 512; or: ./build_all.sh 16 128
```

| Step | Script | Output | Cost on JUPITER (one login node) |
|---|---|---|---|
| hidden grid O800 | `make_grid.py` | `graphs/grid-o800.npz` | seconds |
| synthetic dataset, O2560 | `make_dataset.py` | `pasc27-o2560-synthetic.zarr`, 35 GB (4 distinct dates, 400 linked) | 1 to 2 minutes |
| base graph | `build_graph.py graph_k17.yaml` | `graphs/o800_k17.pt`, 4 GB | 13 minutes, 50 GB of host memory |
| EQ graph per group size | `../graphs/build_eq_graph.py` | `graphs/o800_k17_eq<G>.pt` + `.data_perm.npy`, 4 GB each | under a minute each |
| halo sizes of both partitions | `../graphs/halo_static.py` | `out/o800_k17_halo_static.json` | minutes |

The dataset holds random values with the statistics of the variables (`dataset_template.json`); the step time does
not depend on the values, the loss does. If hard links are not possible on your file system, set `PASC27_LINK=sym`
or `copy`. Expected edge counts of the base graph: 37,512,972 (encoder), 44,009,600 (processor), 78,919,680 (decoder).

## 4. Run

One job per group size; the variants of a job run back to back in the same allocation. For 128 GPUs on 4-GPU nodes:

```bash
export PASC27_PORTABLE=$PWD      # the batch script finds env.sh through it
sbatch --nodes=32 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=<cores per GPU> --exclusive --time=01:00:00 \
       run_scaling.sh 128 "eq bands"
```

First a short test at full size: `run_scaling.sh 16 eq 30` (30 steps). Its output must contain `=== eq-g16: PASS`.

What we would like, in this order (300 steps each; a run takes 3 to 4 minutes of start-up plus 300 steps):

1. **`eq` at 16, 32, 64, 128, 256, 512 GPUs**: the main series (equal-area regions).
2. `bands` at 128, 256, 512: latitude bands, where the two partitions differ.
3. `eq-noop` at 512 (and 256): no gradient reduction, to see what the reduction costs at the largest size.
4. Optional: `PASC27_TRACE=1` for `eq` at 512 (profiler traces of two steps on six ranks, about 200 MB).

A second run of a configuration in the same allocation (`"eq eq-noop"` or a second job) tells how much runs vary.

## 5. Results

```bash
python collect.py            # table and out/portable_results.json
```

The step time is the time of a step on its slowest rank (start to end of the step, without the wait for the next
sample), as the mean over steps 100 to 269. Please send back `out/portable_results.json`, the job output of each run
(it prints the PyTorch, CUDA and NCCL versions and the GPU model), `out/o800_k17_halo_static.json`, and a line on the
system: GPUs per node, interconnect, how the nodes of a job were placed.

For comparison, JUPITER (GH200, 4 GPUs with 96 GB per node, InfiniBand; December 2026; ms per step):

| GPUs per model group | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| `eq` | 5,466 | 2,761 | 1,426 | 751 | 436 | 339 |
| `bands` | 5,466 | 2,794 | 1,455 | 824 | 543 | 391 |
| `eq-noop` | | | | | 398 | 288 |
| peak memory allocated per GPU (GB) | 64 | 51 | 47 | 44 | 36 | 32 |

The loss after 300 steps was 0.054 on JUPITER with the original dataset; with the random values of the synthetic
dataset it will differ.

## Notes

- **Known problem.** On JUPITER a few runs at 64 GPUs per model group ended with a non-finite loss or an illegal
  memory access; the cause is under investigation and it has not appeared at other group sizes. A run with a
  non-finite loss is faster than a real one and must not be read as a result: `run_scaling.sh` prints `FAIL` for it
  and `collect.py` marks it. If you see it, at any group size, that is valuable information.
- **Group sizes.** Any multiple of the GPUs per node works (JUPITER also ran 180). `build_all.sh <G>` builds the
  EQ graph of a further size. The encoder and decoder are processed in 64/G and 128/G chunks (at least one), chosen
  for 96 GB GPUs.
- **GPUs with less than 96 GB.** Not tried. With 80 GB, 16 GPUs may not hold a sample (peak 64 GB allocated, 89 GB
  reserved on JUPITER); start at 32 GPUs (51 GB), or raise the number of chunks with
  `PASC27_EXTRA="model.encoders.0.mapper.num_chunks=<n> model.decoders.0.mapper.num_chunks=<n>"`. `PASC27_EXTRA`
  takes any further overrides of the configuration; they come after those of `run_scaling.sh`.
- **CPU cores.** `srun` does not take `--cpus-per-task` over from `sbatch` on recent Slurm versions; the launch check
  prints the cores a task has and warns if they are fewer than the data-loader processes. Pass it through
  `PASC27_SRUN_ARGS` if needed. The runs of the paper did not pass it.
- **Address of rank 0.** `run_scaling.sh` takes it from `hostname -i` on the batch node. If that is not an address
  the other nodes can reach, `export MASTER_ADDR=<address>` in `env.sh`.
- **Graph builders.** We recommend installing `torch_cluster` (see `requirements.txt`), as in our environment;
  without it anemoi-graphs builds the edges with scikit-learn.
- **Graph on node-local storage.** Every rank reads the 4 GB graph at start-up. With `PASC27_STAGE_DIR=/tmp` the
  script copies it to every node first and leaves the copy there.
- **Without Slurm.** The training uses PyTorch Lightning's cluster detection. Outside Slurm, start one process per GPU
  with `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK` and `LOCAL_RANK` set, and replace
  `SLURM_GPUS_PER_NODE` / `SLURM_NNODES` (read by `../config/system/hardware/slurm.yaml`) by the overrides
  `system.hardware.num_gpus_per_node` and `system.hardware.num_nodes`. This path has not been tested.
- **Differences from the runs of the paper.** The data are random instead of the benchmark dataset of ECMWF (same
  layout, same variables and statistics). The grid coordinates are computed here and agree with those of the
  original dataset to 4e-12 degrees. Built with these scripts on JUPITER, the base graph and the EQ graph and data
  permutation for 32 GPUs are identical, bit for bit, to those of the paper's runs (with `torch_cluster`).
- **Everything else** (configuration in `../config`, launch settings, callbacks, switches) is that of the paper's
  runs. The launch scripts of those runs are specific to JUPITER and are not part of this branch;
  `../environment/pip-freeze.lock` lists the full Python environment of the runs.

Contact: Jan Polster (ECMWF).
