import argparse
import logging
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from seesawml.commands import Command
from seesawml.utils.setup.run_setup import EXPORTED
from seesawml.utils.submit.freeze import (
    TRAINING_SUBCOMMANDS,
    freeze_resolved_config,
    recover_log_level_flag,
    resolve_run_name,
)
from seesawml.utils.submit.slurm_handler import SlurmHandler

_DEFAULT_IMAGE = "gitlab-registry.cern.ch/ijs-f9-ljubljana/seesawml:latest"

# perlmutter GPU node: 4 x A100, 64 physical cores / 128 logical CPUs defaults
_LOGICAL_CPUS_PER_NODE = 128
_LOGICAL_CPUS_PER_GPU = _LOGICAL_CPUS_PER_NODE // 4


def _slurm_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "subcommand",
        type=str,
        help="seesawml subcommand to run on the worker.",
    )
    parser.add_argument(
        "-t",
        "--tag",
        default=None,
        type=str,
        help="Slurm job tag / name (default: seesawml_<subcommand>).",
    )
    parser.add_argument(
        "-A",
        "--account",
        default="m2616",
        type=str,
        help="NERSC project to charge (e.g. m2616). GPU jobs use the project's _g GPU "
        "allocation automatically (m2616 -> m2616_g).",
    )
    parser.add_argument(
        "-C",
        "--constraint",
        default=None,
        type=str,
        help="Node type constraint (default: 'gpu' when --gpus-per-node > 0, else 'cpu').",
    )
    parser.add_argument(
        "-q",
        "--qos",
        default="regular",
        type=str,
        help="Quality of service / queue: a plain name like regular, preempt, debug.",
    )
    parser.add_argument(
        "-N",
        "--nodes",
        default=1,
        type=int,
        help="Number of nodes (== Lightning num_nodes).",
    )
    parser.add_argument(
        "-g",
        "--gpus-per-node",
        default=1,
        type=int,
        help="GPUs per node (== Lightning devices, torchrun forks one rank per GPU). 0 for a CPU job.",
    )
    parser.add_argument(
        "-c",
        "--cpus-per-task",
        default=None,
        type=int,
        help=f"Logical CPUs for the per-node container (default: {_LOGICAL_CPUS_PER_GPU} x GPUs, "
        f"else {_LOGICAL_CPUS_PER_NODE} for a CPU job).",
    )
    parser.add_argument(
        "--time",
        default="01:00:00",
        type=str,
        help="Walltime limit HH:MM:SS.",
    )
    parser.add_argument(
        "--image",
        default=_DEFAULT_IMAGE,
        type=str,
        help=f"podman-hpc image (pull it first: `podman-hpc pull <image>`). Default: {_DEFAULT_IMAGE}.",
    )
    parser.add_argument(
        "-b",
        "--bind",
        action="append",
        default=None,
        metavar="SRC[:DST]",
        help="Extra path to bind into the container (repeatable). Identity-mounted if no ':DST'. "
        "The directories named by the ANALYSIS_ML_*_DIR env vars are bound automatically. Example: "
        "--bind /pscratch/sd/j/jgavrano/data:/data",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Put TMPDIR on /dev/shm (node-RAM tmpfs) instead of the scratch filesystem, "
        "binding the host /dev/shm into the container. Use when a dataset fits in node memory.",
    )
    parser.add_argument(
        "-n",
        "--n-resubmit",
        default=0,
        type=int,
        help="Stitch N short allocations into one training run (train only).",
    )


def _collect_binds(extra: list[str] | None, seesawml_dir: str) -> list[tuple[str, str]]:
    """Directories to bind into the container, mapped to the same path inside so
    the forwarded ANALYSIS_ML_* paths resolve identically on the worker.
    """
    binds: list[tuple[str, str]] = []
    seen: set[str] = set()

    if seesawml_dir and seesawml_dir not in seen and Path(seesawml_dir).exists():
        seen.add(seesawml_dir)
        binds.append((seesawml_dir, seesawml_dir))

    for var in EXPORTED:
        if not var.endswith("_DIR"):
            continue
        value = os.environ.get(var)
        if value and value not in seen and Path(value).exists():
            seen.add(value)
            binds.append((value, value))

    for entry in extra or []:
        src, _, dst = entry.partition(":")
        dst = dst or src
        if (src, dst) not in binds:
            binds.append((src, dst))

    return binds


def _inject_trainer_overrides(
    subcommand: str,
    overrides: list[str],
    nodes: int,
    gpus_per_node: int,
    use_gpu: bool,
) -> list[str]:
    if subcommand not in TRAINING_SUBCOMMANDS or not use_gpu:
        return overrides

    keys = {o.split("=", 1)[0] for o in overrides if "=" in o}
    injected = list(overrides)
    if "experiment_config.devices" not in keys:
        injected.append(f"++experiment_config.devices={gpus_per_node}")

    if "experiment_config.num_nodes" not in keys:
        injected.append(f"++experiment_config.num_nodes={nodes}")

    return injected


def _inject_resubmit_overrides(
    subcommand: str,
    overrides: list[str],
    n_resubmit: int,
) -> list[str]:
    """Pin the resume settings so every chain link continues the same training.

    The run name is pinned directly into the frozen config (see
    `freeze_resolved_config`), not via an override, so it is not repeated here.
    """
    if subcommand != "train" or n_resubmit < 2:
        return overrides

    return list(overrides) + [
        "++backbone_config.checkpoint.load=last.ckpt",
        "++backbone_config.checkpoint.continue_training=true",
        "++backbone_config.checkpoint.resume_if_exists=true",
        "++training_config.training.save_last=true",
    ]


def _build_resubmit_block(script_path: str, n_resubmit: int, last_ckpt: str) -> str:
    """Bash prepended to the job body that self-resubmits the next chain link."""
    if n_resubmit < 2:
        return ""

    return (
        f'RESUBMIT_REMAINING="${{1:-{n_resubmit}}}"\n'
        "# Progress gate: a non-first link continues only if the previous link checkpointed.\n"
        f'if [ "${{RESUBMIT_REMAINING}}" -ne {n_resubmit} ] && [ ! -f "{last_ckpt}" ]; then\n'
        f'    echo "No checkpoint at {last_ckpt} - previous link made no progress. Stopping chain."\n'
        "    exit 0\n"
        "fi\n"
        "# Queue the next link before starting work (afternotok => runs only on timeout/failure).\n"
        'if [ "${RESUBMIT_REMAINING}" -gt 1 ]; then\n'
        "    NEXT=$((RESUBMIT_REMAINING - 1))\n"
        f'    sbatch --dependency=afternotok:"${{SLURM_JOB_ID}}" "{script_path}" "${{NEXT}}" \\\n'
        '        || echo "WARNING: could not queue next chain link"\n'
        "fi\n\n"
    )


def _build_cli_invocation(
    subcommand: str,
    tag: str,
    frozen_dir: Path,
    use_gpu: bool,
    gpus_per_node: int,
    nodes: int,
) -> str:
    log_flag = " ".join(recover_log_level_flag())
    config_flags = f'--config-dir "{frozen_dir}" --config-name {tag}'
    cli_args = " ".join(p for p in (config_flags, log_flag, subcommand) if p)

    if not use_gpu:
        launcher = "python -m seesawml.cli"
    elif nodes > 1:
        launcher = (
            f"torchrun --nnodes={nodes} --node-rank=$SLURM_NODEID --nproc-per-node={gpus_per_node} "
            "--rdzv-backend=c10d --rdzv-endpoint=$MASTER_ADDR:$MASTER_PORT -m seesawml.cli"
        )
    else:
        launcher = f"torchrun --standalone --nproc-per-node={gpus_per_node} -m seesawml.cli"

    return f"{launcher} {cli_args}".strip()


def _build_job_body(
    image: str,
    base_dir: str,
    binds: list[tuple[str, str]],
    cli_invocation: str,
    setup_script: str,
    use_gpu: bool,
    in_memory: bool,
) -> str:
    tmpdir = "/dev/shm/seesawml-${USER:-job}-${SLURM_JOB_ID}" if in_memory else f"{base_dir}/tmp"

    body = "export OMP_NUM_THREADS=1\nexport COLUMNS=200\nexport PYTHONFAULTHANDLER=1\n"
    if use_gpu:
        body += "export NCCL_DEBUG=INFO\n"
        body += 'export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)\n'
        body += "export MASTER_PORT=29500\n"

    for key in sorted(os.environ):
        if key.startswith("ANALYSIS_"):
            body += f'export {key}="{os.environ[key]}"\n'

    body += f'export TMPDIR="{tmpdir}"\nexport SRUN_CPUS_PER_TASK="${{SLURM_CPUS_PER_TASK}}"\n\n'

    gpu_flags = "--gpu --nccl-cu13 " if use_gpu else ""
    bind_lines = "".join(f"    -v {src}:{dst} \\\n" for src, dst in binds)

    env_fwd = "-e TMPDIR -e OMP_NUM_THREADS -e COLUMNS -e PYTHONFAULTHANDLER"
    if use_gpu:
        env_fwd += " -e NCCL_DEBUG -e MASTER_ADDR -e MASTER_PORT -e SLURM_NODEID"

    inner = f'mkdir -p "$TMPDIR" && source "{setup_script}" && {cli_invocation}'
    body += (
        f"srun --label podman-hpc run --rm --ipc=host {gpu_flags}\\\n"
        f"    --workdir {base_dir} \\\n"
        f"{bind_lines}"
        f"    -e 'ANALYSIS_*' \\\n"
        f"    {env_fwd} \\\n"
        f'    "{image}" \\\n'
        f"    bash -lc '{inner}'"
    )

    return body


def _slurm_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    base_dir = os.environ.get("ANALYSIS_ML_OUTPUT_DIR")
    if not base_dir:
        raise RuntimeError("ANALYSIS_ML_OUTPUT_DIR is not set; cannot stage slurm job.")

    config_dir = getattr(args, "config_dir", None)
    config_name = getattr(args, "config_name", None)
    if not config_dir or not config_name:
        raise RuntimeError("config_dir/config_name are not set on the parsed args!")

    batch_dir = Path(base_dir) / "slurm"
    batch_path = batch_dir / "batch"
    log_path = batch_dir / "batch_logs"
    frozen_dir = batch_dir / "frozen_configs"
    for directory in (batch_path, log_path, frozen_dir):
        directory.mkdir(parents=True, exist_ok=True)

    handler = SlurmHandler(
        batch_path=str(batch_path),
        log_path=str(log_path),
        base_dir=base_dir,
    )

    gpus_per_node = args.gpus_per_node
    use_gpu = gpus_per_node > 0

    if args.cpus_per_task is not None:
        cpus_per_task = args.cpus_per_task
    elif use_gpu:
        cpus_per_task = _LOGICAL_CPUS_PER_GPU * gpus_per_node
    else:
        cpus_per_task = _LOGICAL_CPUS_PER_NODE

    constraint = args.constraint if args.constraint is not None else ("gpu" if use_gpu else "cpu")

    run_name = resolve_run_name(cfg) if args.subcommand in TRAINING_SUBCOMMANDS else None
    tag = args.tag or run_name or f"seesawml_{args.subcommand}"

    account = f"{args.account}_g" if use_gpu and not args.account.endswith("_g") else args.account

    handler["account"] = account
    handler["constraint"] = constraint
    handler["qos"] = args.qos
    handler["nodes"] = args.nodes
    handler["ntasks-per-node"] = 1
    if use_gpu:
        handler["gpus-per-node"] = gpus_per_node

    handler["cpus-per-task"] = cpus_per_task
    handler["time"] = args.time
    handler["job-name"] = tag
    handler["output"] = f"{log_path}/%x-%j.out"
    handler["error"] = f"{log_path}/%x-%j.err"

    forwarded_args: list[str] = list(getattr(args, "overrides", None) or [])
    overrides = _inject_trainer_overrides(
        args.subcommand,
        forwarded_args,
        nodes=args.nodes,
        gpus_per_node=gpus_per_node,
        use_gpu=use_gpu,
    )
    n_resubmit = int(getattr(args, "n_resubmit", 0) or 0)
    if n_resubmit >= 2 and args.subcommand != "train":
        raise RuntimeError(f"--n-resubmit chains only `train`, not {args.subcommand!r}.")

    resubmit_block = ""
    if n_resubmit >= 2:
        if run_name is None:
            raise RuntimeError("--n-resubmit requires a resolved run_name (training subcommand only).")

        overrides = _inject_resubmit_overrides(args.subcommand, overrides, n_resubmit)
        save_path = OmegaConf.select(cfg, "backbone_config.checkpoint.save_path") or os.path.join(
            os.environ["ANALYSIS_ML_MODELS_DIR"], "checkpoints", run_name
        )
        last_ckpt = os.path.join(save_path, "last.ckpt")
        script_path = str(handler.batch_file_path(tag))
        resubmit_block = _build_resubmit_block(script_path, n_resubmit, last_ckpt)

    frozen_path = freeze_resolved_config(config_dir, config_name, overrides, frozen_dir, tag, run_name)

    cli_invocation = _build_cli_invocation(
        args.subcommand, tag, frozen_dir, use_gpu=use_gpu, gpus_per_node=gpus_per_node, nodes=args.nodes
    )

    seesawml_dir = str(Path(os.path.dirname(os.path.abspath(__file__))).parents[2])
    setup_script = f"{seesawml_dir}/seesawml/utils/setup/setup.sh"

    body = resubmit_block + _build_job_body(
        image=args.image,
        base_dir=base_dir,
        binds=_collect_binds(args.bind, seesawml_dir),
        cli_invocation=cli_invocation,
        setup_script=setup_script,
        use_gpu=use_gpu,
        in_memory=args.in_memory,
    )

    logging.info(f"Staging `{args.subcommand}` as tag {tag!r} (frozen config: {frozen_path})")
    if n_resubmit >= 2:
        logging.info(f"Self-resubmitting chain: up to {n_resubmit} jobs of {args.time} each.")

    handler.send_job(body, tag)


slurm = Command(
    name="slurm",
    help=(
        "Submit a `seesawml <subcommand>` invocation as a Slurm job.\n"
        "\n"
        "Use `--` to separate slurm-side flags from forwarded Hydra overrides.\n"
        "\n"
        "Examples:\n"
        "  # single-GPU training run (default), 6h walltime, override the run_name\n"
        "  seesawml slurm train --time 06:00:00 -- experiment_config.run_name=foo\n"
        "\n"
        "  # CPU-only HDF5 conversion (no GPUs), 2h walltime\n"
        "  seesawml slurm convert --gpus-per-node 0 --time 02:00:00 -- hdf5_config=ttHcc_2L\n"
        "\n"
        "experiment_config.devices/num_nodes are injected to match the allocation for\n"
        "train/validate/test unless you pass them yourself.\n"
        "The script is written but NOT submitted - run the printed `sbatch ...` to launch.\n"
        "Docs: https://docs.nersc.gov/."
    ),
    add_args=_slurm_add_args,
    run=_slurm_run,
)
