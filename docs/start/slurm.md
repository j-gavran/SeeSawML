# Slurm

This guide covers running SeeSawML on [NERSC Perlmutter](https://docs.nersc.gov/), which uses the Slurm scheduler and the `podman-hpc` container runtime. It walks through the one-time setup (container image + environment), submitting jobs with `seesawml slurm`, and monitoring them.

The workflow mirrors the [lxplus/condor guide](lxplus.md): preprocess on a login node (or a CPU job), then submit `train` to the batch queue. The difference is that Perlmutter uses `sbatch`/`srun` instead of HTCondor, and `podman-hpc` instead of Singularity.

## Setup

### 1. Environment variables

Set the [environment variables](environment.md) as usual, but point the paths at Perlmutter's scratch filesystem (`/pscratch/sd/<l>/<user>/...`) rather than your home directory - `$HOME` has a small quota and is not meant for large data or job I/O.

!!! warning "Keep data and output on `/pscratch`"
    Job I/O against `$HOME` (`/global/homes/...`) is slow and quota-limited. Put `ANALYSIS_ML_OUTPUT_DIR`, `ANALYSIS_ML_DATA_DIR`, and `UV_CACHE_DIR` on `/pscratch` (`scp` your inputs there). Note that `/pscratch` is purged periodically - move anything you want to keep to permanent storage.

### 2. Pull the container image

Perlmutter runs containers with `podman-hpc`. Pull the SeeSawML image once on a login node, it is then available read-only on every compute node.

```shell
podman-hpc pull gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:latest
```

Verify it is available:

```shell
podman-hpc images
```

You can run the image with:
```shell
podman-hpc run --rm -it --gpu --nccl-cu12 -v $SCRATCH:$SCRATCH -v $HOME:$HOME --ipc=host gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:latest /bin/bash
```

## Submitting jobs

Submit any `seesawml` subcommand as a Slurm job with:

```shell
seesawml slurm <subcommand> [slurm flags] [-- hydra overrides]
```

Use `--` to separate the Slurm-side flags from the Hydra config overrides that are forwarded to the job. Get the full flag list with `seesawml slurm --help`.

!!! important "The script is written, not submitted"
    `seesawml slurm ...` generates an `sbatch` script and prints the command to launch it - it does not submit for you. The script is written to `${ANALYSIS_ML_OUTPUT_DIR}/slurm/batch/sbatch_<tag>.sh`. Copy the printed `sbatch ...` line and run it from a login node to actually queue the job. This lets you inspect or tweak the script first.

### Slurm flags

| Flag | Default | Description |
|---|---|---|
| `subcommand` | _(required)_ | The `seesawml` subcommand to run on the worker (positional), e.g. `train`, `convert`. |
| `-t` / `--tag` | `seesawml_<subcommand>` | Job name, also used in the script and log filenames. |
| `-A` / `--account` | `m2616` | NERSC project to charge. Override with your own allocation. GPU jobs are charged to the `_g` variant automatically. |
| `-C` / `--constraint` | `gpu` (or `cpu`) | Node type. Defaults to `gpu` when `--gpus-per-node > 0`, else `cpu`. |
| `-q` / `--qos` | `regular` | Quality of service / queue (see table below). |
| `-N` / `--nodes` | `1` | Number of nodes (maps to Lightning `num_nodes`). |
| `-g` / `--gpus-per-node` | `1` | GPUs per node (maps to Lightning `devices`; `torchrun` forks one rank per GPU). Set `0` for a CPU-only job. |
| `-c` / `--cpus-per-task` | `32 × GPUs` (or `128` for CPU) | Logical CPUs for the per-node container. |
| `--time` | `01:00:00` | Walltime limit, `HH:MM:SS`. |
| `--image` | `…/seesawml:latest` | `podman-hpc` image to run (pull it first). |
| `-b` / `--bind` | _(auto)_ | Extra path to bind into the container (repeatable). The `ANALYSIS_ML_*_DIR` directories are bound automatically. |
| `--requeue` | off | Allow Slurm to requeue the job and forward `--signal` so Lightning can checkpoint before preemption. |
| `--signal` | `SIGUSR1@90` | Signal sent before preemption (used with `--requeue`). |
| `--in-memory` | off | Put `TMPDIR` on `/dev/shm` (node RAM) instead of scratch. Use when the dataset fits in node memory. |

!!! note "How GPU jobs are launched"
    A Perlmutter GPU node has 4x A100 GPUs and 128 logical CPUs. GPU jobs run one `podman-hpc` container per node (`--ntasks-per-node=1`) and use `torchrun --nproc-per-node=<gpus>` to fork one rank per GPU inside that container - the ranks share a network namespace so the DDP rendezvous works over localhost. For a full-node run use `--gpus-per-node 4`; `experiment_config.devices`/`num_nodes` are injected to match for `train`/`validate`/`test`. Multi-node (`-N > 1`) uses `torchrun`'s `c10d` rendezvous at `$MASTER_ADDR:$MASTER_PORT`.

### QOS / queues

| `--qos` | Runs as (GPU) | Use case |
|---|---|---|
| `regular` | `gpu_regular` | Normal-priority production runs (default). |
| `debug` | `gpu_debug` | Fast turnaround for short tests (≤ 30 min, ≤ 2 nodes). |
| `preempt` | `gpu_preempt` | Discounted, preemptible - can be killed with ~1 min notice. Requires `--time` ≥ `02:00:00` and the `_g` account (handled automatically); pair with `--requeue` and a checkpoint-capable run. |
| `interactive` | `gpu_interactive` | Interactive allocations (`salloc`). |
| `shared` | `gpu_shared` | Fractional GPU (share a node) for small jobs. |

For a CPU job (`--gpus-per-node 0`) the plain QOS and base (non-`_g`) account are used as-is.

!!! warning "`preempt` requires `--time` of at least 2 h"
    The `preempt` QOS guarantees a minimum runtime before a job can be preempted, so a walltime under `02:00:00` is rejected at submit with `Job request does not match any supported policy`. The default `--time` is `01:00:00`, so pass `--time 02:00:00` (or longer) for `preempt` jobs - `regular`/`debug` have no such floor.

!!! tip "Interactive node"
    A GPU interactive node can be started with:
    ```shell
    salloc -N 1 -C gpu -G 1 -q interactive -t 01:00:00 -A <your_account>
    ```
    where `-A <your_account>` is the account to charge the compute time against. This is your NERSC project/allocation code (often something like m1234 or with a _g suffix for GPU hours), not your username.

### Examples

```shell
# Single-GPU training, 6h walltime, custom run name
seesawml slurm train --time 06:00:00 -- experiment_config.run_name=foo

# Full GPU node (4 GPUs), 12h
seesawml slurm train -g 4 --time 12:00:00

# Multi-node: 2 nodes x 4 GPUs
seesawml slurm train -N 2 -g 4 --time 12:00:00

# CPU-only HDF5 conversion (no GPUs), 2h
seesawml slurm convert --gpus-per-node 0 --time 02:00:00 -- hdf5_config=ttHcc_2L
```

Each command prints the path of the generated script and the `sbatch` line to run, e.g.:

```
Submit from a login node: sbatch /pscratch/sd/j/jgavrano/ml_output/slurm/batch/sbatch_seesawml_train.sh
```

## Monitoring jobs

### Check the queue

```shell
squeue --me                 # all your jobs
squeue -j <jobid>           # one job
squeue --me --start         # estimated start time for pending jobs
sqs                         # NERSC wrapper for squeue (shows rank/priority)
```

The `ST` (state) column is the key field: `PD` = pending (waiting in queue), `R` = running, `CG` = completing. For a pending job, the `NODELIST(REASON)` column explains why it is waiting (e.g. `Priority` = simply waiting its turn; `Resources` = waiting for nodes to free up).

### Watch it live

```shell
watch -n 30 squeue --me     # refresh every 30s; wait for ST to flip PD -> R
```

### Detailed status

```shell
scontrol show job <jobid>   # full detail: nodes, time limit, QOS, reason
```

### Follow the job output

`seesawml slurm` writes logs to `${ANALYSIS_ML_OUTPUT_DIR}/slurm/batch_logs/<tag>-<jobid>.out` (and `.err`):

```shell
tail -f ${ANALYSIS_ML_OUTPUT_DIR}/slurm/batch_logs/seesawml_train-<jobid>.out
```

The job header prints the hostname and job ID at the top of the log, so you can confirm which node it landed on. Because there is one `srun` task per GPU, each line is prefixed with its task id (`0:`, `1:`, ...) - so a multi-GPU run repeats the setup/log lines once per rank.

### After it finishes

```shell
sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS,ReqMem
seff <jobid>                # CPU/GPU/memory efficiency summary
```

### Cancel a job

```shell
scancel <jobid>
scancel --me                # cancel all your jobs
```
