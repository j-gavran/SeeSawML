import argparse
import logging
import os
import sys
from pathlib import Path

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.setup.run_setup import EXPORTED
from seesawml.utils.submit.condor_handler import CondorHandler

# subcommands whose Trainer reads `experiment_config.{devices,num_nodes}`
_TRAINING_SUBCOMMANDS = frozenset({"train", "validate", "test"})


def _condor_add_args(parser: argparse.ArgumentParser) -> None:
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
        help="Condor job tag (default: seesawml_<subcommand>).",
    )
    parser.add_argument(
        "--universe",
        default="vanilla",
        type=str,
        help="Condor universe.",
    )
    parser.add_argument(
        "--cpu",
        default=1,
        type=int,
        help="Number of CPUs to request.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        type=int,
        help="Number of GPUs to request.",
    )
    parser.add_argument(
        "--min-cuda-capability",
        default=7.5,
        type=float,
        help="Minimum CUDA compute capability required (only applied when --gpu is set). "
        "Default 7.5 excludes Volta V100 (CC 7.0), whose kernels are not shipped in "
        "modern PyTorch CUDA wheels.",
    )
    parser.add_argument(
        "--memory",
        default=None,
        type=int,
        help="RAM to request in GB (overrides the per-core default).",
    )
    parser.add_argument(
        "--disk",
        default=None,
        type=int,
        help="Scratch disk to request in GB (overrides the per-core default).",
    )
    parser.add_argument(
        "-f",
        "--jobflavour",
        default=None,
        choices=["espresso", "microcentury", "longlunch", "workday", "tomorrow", "testmatch", "nextweek"],
        type=str,
        help="Condor job flavour.",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        type=int,
        help="Runtime in seconds.",
    )
    parser.add_argument(
        "--maxruntime",
        default=None,
        type=int,
        help="Max runtime in seconds.",
    )
    parser.add_argument(
        "--requirements",
        default=None,
        type=str,
        choices=["AlmaLinux9", "CentOS7"],
        help="OS requirement (default: any).",
    )
    parser.add_argument(
        "--container",
        default='"/eos/user/j/jgavrano/containers/seesawml.sif"',
        type=str,
        help="Singularity container path (quoted).",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Stage TMPDIR on tmpfs (/dev/shm) instead of the condor scratch disk. Sized against --memory, not --disk.",
    )


def _recover_top_level_flags() -> list[str]:
    """Recover top-level `seesawml` flags (e.g. `--config-name`) that the parent
    CLI consumed before dispatching to `condor`, so we can re-emit them on the
    remote worker. Keeps non-default values only.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config-dir", default=None)
    pre.add_argument("--config-name", default=None)
    pre.add_argument("--log-level", default=None)
    parsed, _ = pre.parse_known_args(sys.argv[1:])

    flags: list[str] = []
    if parsed.config_name is not None:
        flags += ["--config-name", parsed.config_name]

    if parsed.log_level is not None:
        flags += ["--log-level", parsed.log_level]

    return flags


def _inject_trainer_overrides(subcommand: str, overrides: list[str], devices: int | None, use_gpu: bool) -> list[str]:
    if subcommand not in _TRAINING_SUBCOMMANDS or not use_gpu:
        return overrides

    keys = {o.split("=", 1)[0] for o in overrides if "=" in o}
    injected = list(overrides)
    if "experiment_config.devices" not in keys:
        injected.append(f"++experiment_config.devices={devices}")
    if "experiment_config.num_nodes" not in keys:
        injected.append("++experiment_config.num_nodes=1")

    return injected


def _build_remote_command(subcommand: str, subargs: list[str], use_gpu: bool, in_memory: bool) -> str:
    command = "export OMP_NUM_THREADS=1\nexport COLUMNS=200\n"
    if in_memory:
        command += 'export TMPDIR="/dev/shm/seesawml-${USER:-job}-$$"\n'
    else:
        command += 'export TMPDIR="${CURRENT_DIR}/tmp"\n'

    command += 'mkdir -p "${TMPDIR}"\n'

    for export_name in EXPORTED.keys():
        value = os.environ.get(export_name)
        if value is not None:
            command += f"\nexport {export_name}={value}"

    seesawml_dir = Path(os.path.dirname(os.path.abspath(__file__))).parents[2]
    site_packages = "${TMPDIR}/site-packages"

    command += '\necho "Installing SeeSawML..."\n'
    command += f"uv pip install --system {seesawml_dir} --no-deps --no-cache --target={site_packages}\n"
    command += f"export PYTHONPATH={site_packages}:$PYTHONPATH\n"
    command += "python -m seesawml.utils.setup.run_setup\n"

    command += "cd ${BASE_DIR}\n"

    if use_gpu:
        command += 'echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"\n'
        command += 'echo "Checking CUDA version..."\n'
        command += "(nvcc --version || nvidia-smi)\n"

    top_flags = " ".join(_recover_top_level_flags())
    forwarded = " ".join(subargs)
    cli_invocation = " ".join(p for p in ("python -m seesawml.cli", top_flags, subcommand, forwarded) if p)
    command += 'echo "Running seesawml job"\n'
    command += f"{cli_invocation}\n"
    command += 'echo "Job done"\n'

    command += "cd ${CURRENT_DIR}"

    return command


def _condor_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    if args.jobflavour is None and args.runtime is None and args.maxruntime is None:
        raise ValueError("Specify --jobflavour, --runtime, or --maxruntime!")

    base_dir = os.environ.get("ANALYSIS_ML_OUTPUT_DIR")
    if not base_dir:
        raise RuntimeError("ANALYSIS_ML_OUTPUT_DIR is not set; cannot stage condor job.")

    batch_dir = Path(base_dir) / "condor"
    batch_path = batch_dir / "batch"
    log_path = batch_dir / "batch_logs"
    for directory in (batch_path, log_path):
        directory.mkdir(parents=True, exist_ok=True)

    handler = CondorHandler(
        batch_path=str(batch_path),
        log_path=str(log_path),
        base_dir=base_dir,
    )

    handler["universe"] = args.universe
    handler["cpu"] = args.cpu
    handler["gpu"] = args.gpu
    handler["memory"] = args.memory * 1024 if args.memory else None
    handler["disk"] = args.disk * 1024 * 1024 if args.disk else None
    handler["jobflavour"] = args.jobflavour
    handler["runtime"] = args.runtime
    handler["maxruntime"] = args.maxruntime

    requirement_exprs: list[str] = []
    if args.requirements:
        requirement_exprs.append(f'OpSysAndVer == "{args.requirements}"')

    if args.gpu:
        requirement_exprs.append(f"GPUs_Capability >= {args.min_cuda_capability}")

    if requirement_exprs:
        handler["requirements"] = " && ".join(f"({expr})" for expr in requirement_exprs)

    handler["container"] = args.container
    nv_flag = "--nv " if args.gpu else ""
    handler["containerargs"] = f'"{nv_flag}--writable-tmpfs --bind /eos --bind /afs"'

    forwarded_args: list[str] = list(getattr(args, "overrides", None) or [])
    overrides = _inject_trainer_overrides(
        args.subcommand,
        forwarded_args,
        devices=args.gpu,
        use_gpu=bool(args.gpu),
    )

    command = _build_remote_command(
        args.subcommand,
        overrides,
        use_gpu=bool(args.gpu),
        in_memory=args.in_memory,
    )

    tag = args.tag or f"seesawml_{args.subcommand}"
    logging.info(f"[condor] submitting `{args.subcommand} {' '.join(overrides)}` as tag {tag!r}")
    handler.send_job(command, tag)


condor = Command(
    name="condor",
    help=(
        "Submit a `seesawml <subcommand>` invocation as an HTCondor job.\n"
        "\n"
        "Use `--` to separate condor-side flags from forwarded args.\n"
        "\n"
        "Examples:\n"
        "  # 1-GPU training run, 8h walltime, override the run_name\n"
        "  seesawml condor train --gpu 1 --jobflavour workday -- experiment_config.run_name=foo\n"
        "\n"
        "  # multi-source HDF5 conversion, 2h walltime\n"
        "  seesawml condor convert --jobflavour longlunch -- hdf5_config=ttHcc_2L\n"
        "\n"
        "  # fit per-source feature scalers on 8 CPUs, 1h walltime\n"
        "  seesawml condor scale --cpu 8 --jobflavour microcentury\n"
        "\n"
        "  # custom runtime in seconds, custom job tag\n"
        "  seesawml condor train --gpu 1 --runtime 7200 --tag train_custom -- experiment_config.limit_train_batches=50\n"
        "\n"
        "Resources scale by --cpu/--gpu (3 GB RAM + 20 GB disk per core).\n"
        "Docs: https://batchdocs.web.cern.ch/index.html."
    ),
    add_args=_condor_add_args,
    run=_condor_run,
)
