import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, ListConfig
from rich.console import Console

from seesawml.commands import Command
from seesawml.utils.helpers import TmpStager, load_config
from seesawml.utils.k_folding import KFolding, fold_run_name
from seesawml.utils.logging import logger
from seesawml.utils.rucio_utils import run_rucio
from seesawml.utils.setup.run_setup import forwarded_exports, plugin_dirs
from seesawml.utils.submit.arc_handler import ArcHandler, WorkerSpec
from seesawml.utils.submit.arc_submitter import ArcSubmitter, JobSeries
from seesawml.utils.submit.chain import Step, add_chain_arg, freeze_chain, read_chain
from seesawml.utils.submit.freeze import (
    TRAINING_SUBCOMMANDS,
    cli_arguments,
    data_path_overrides,
    freeze_resolved_config,
    inject_trainer_overrides,
    resolve_run_name,
)

_VEGA = ("arc01.vega.izum.si", "arc02.vega.izum.si", "arc03.vega.izum.si", "arc04.vega.izum.si")
_ARNES = ("hpc.arnes.si",)
_IMAGES_URL = "davs://dcache.sling.si:2880/atlas/jan/containers"
_RUCIO_REPLICAS_URL = "rucio://rucio-lb-prod.cern.ch/replicas"

# the worker script stops the command 5 minutes before the end
_SHORTEST_WALLTIME = 360


@dataclass(frozen=True)
class GpuType:
    """A GPU that jobs can ask for, and the site that has it."""

    clusters: tuple[str, ...]
    image: str
    # the slots a job takes by default on a node, for every number of GPUs it can have there
    slots: dict[int, int]


_GPU_TYPES = {
    # without a GPU it is a job for the CPU queue, which only Vega has
    "a100": GpuType(_VEGA, "seesawml.sif", {0: 32, 1: 32, 2: 64, 3: 64, 4: 64}),
    # the nodes with a V100 have 24 slots and those with two H100 have 64, a job with more cannot end up there
    "h100": GpuType(_ARNES, "seesawml.sif", {1: 26, 2: 32, 4: 96}),
    # the PyTorch of the other image has no kernels for it
    "v100": GpuType(_ARNES, "legacy_seesawml.sif", {1: 8, 2: 16}),
}

# the commands that continue from their last checkpoint in the next job
_RESUMABLE = ("train", "train-kfold", "chain")


def _arc_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "subcommand",
        type=str,
        help="seesawml subcommand to run on the worker. Or `status`, `track`, `kill` or `clean`, with the tags of "
        "jobs that were sent before.",
    )
    add_chain_arg(parser, required=False)
    parser.add_argument(
        "-t",
        "--tag",
        default=None,
        type=str,
        help="ARC job name, and the directory of the job in $ANALYSIS_ML_OUTPUT_DIR/arc. Default: the run name of a "
        "training, the name of the chain, or seesawml_<subcommand>. `train --chain` names every training after its "
        "step.",
    )
    parser.add_argument(
        "-C",
        "--cluster",
        default=None,
        action="append",
        help="ARC computing element to submit to (repeatable). ARC selects between the ones given. "
        "Default: all of the site that has the --gpu-type.",
    )
    parser.add_argument(
        "-g",
        "--gpus",
        default=1,
        type=int,
        help="GPUs to ask for on every node. Use 0 for a CPU job on Vega.",
    )
    parser.add_argument(
        "--gpu-type",
        default="a100",
        choices=list(_GPU_TYPES),
        type=str,
        help="The GPU also chooses the site: a100 is on Vega, h100 and v100 are at Arnes. Default: a100.",
    )
    parser.add_argument(
        "-N",
        "--nodes",
        default=1,
        type=int,
        help="Nodes of one training, each of them with --gpus GPUs.",
    )
    parser.add_argument(
        "-c",
        "--cpus",
        default=None,
        type=int,
        help="Slots to request on every node. The default depends on the GPUs.",
    )
    parser.add_argument(
        "--walltime",
        default="12",
        type=str,
        help="Hours of one job, for example 2. Also takes a unit, for example '90 minutes'. A training saves its "
        "checkpoint and stops in time.",
    )
    parser.add_argument(
        "--total",
        default=None,
        type=str,
        help="Hours of all jobs together, for example 24, rounded up to whole jobs. A training that is not done after "
        "one job continues in the next one until then. Default: one job.",
    )
    parser.add_argument(
        "--memory",
        default=4000,
        type=int,
        help="RAM per slot in MB.",
    )
    parser.add_argument(
        "--priority",
        default=100,
        type=int,
        help="Priority from 1 to 100. ARC submits the job to Slurm with a nice value of 100 minus this. "
        "Default: 100, no penalty. Without a priority ARC takes 50.",
    )
    parser.add_argument(
        "--image-url",
        default=None,
        type=str,
        help=f"Container image URL. Upload the image once with arccp. Default: {_IMAGES_URL}/seesawml.sif, or "
        "legacy_seesawml.sif with an older PyTorch for a v100.",
    )
    parser.add_argument(
        "--image-cache",
        default="invariant",
        choices=["invariant", "check"],
        type=str,
        help="ARC cache policy for the image. 'invariant' keeps serving the copy the site already "
        "cached, even after the URL was overwritten. Pass 'check' on the first job after uploading "
        "a new image with arccp, so the site notices it changed and stages the new one.",
    )
    parser.add_argument(
        "--cache",
        default="invariant",
        choices=["invariant", "check"],
        type=str,
        help="ARC cache policy for the staged inputs. 'invariant' symlinks them from the cache on "
        "Lustre and copies no bytes. 'check' copies every file and adds one remote stat per file "
        "per job.",
    )
    parser.add_argument(
        "-d",
        "--did",
        default=None,
        type=str,
        help="Rucio dataset to stage, as <scope>:<name>. Every file in it becomes one input.",
    )
    parser.add_argument(
        "--prepared",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Carry the scalers and class weights from $ANALYSIS_ML_RESULTS_DIR into the job. On by default, because a "
        "training stops without those of its config.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        type=Path,
        help="Local checkpoint to copy into the job. `validate`, `test` and `onnx-export` load it, a training finds it "
        "as /job/<file name>.",
    )
    parser.add_argument(
        "--poll",
        default=30,
        type=int,
        help="Seconds between arcstat calls.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the job files and stop. Nothing is submitted.",
    )


def walltime_seconds(text: str) -> int:
    """The seconds of a walltime. A plain number is in hours, `90 minutes` has its unit."""
    try:
        return round(float(text) * 3600)
    except ValueError:
        return int(pd.Timedelta(text).total_seconds())


def rucio_file_names(did: str) -> list[str]:
    """List the file names of a rucio dataset, without their scope."""
    scope, separator, _ = did.partition(":")
    if not separator:
        raise ValueError(f"--did {did!r} is not a rucio DID. Write it as <scope>:<name>.")

    # match the scope prefix rather than a column, the table format changes between rucio releases
    pattern = re.compile(rf"{re.escape(scope)}:(\S+)")
    names: list[str] = []
    seen: set[str] = set()

    for line in run_rucio("list-files", did).splitlines():
        match = pattern.search(line)
        if match is None:
            continue

        name = match.group(1)
        if name in seen:
            continue

        seen.add(name)
        names.append(name)

    if not names:
        raise RuntimeError(f"`rucio list-files {did}` listed no file in scope {scope!r}. Check the dataset exists.")

    return names


def _quote_override(override: str) -> str:
    """Single-quote an override that bash would otherwise expand as a glob."""
    for character in ("*", "?", "["):
        if character in override:
            return f"'{override}'"

    return override


def _build_payload(subcommand: str, tag: str, wheel_names: list[str], runtime_overrides: list[str]) -> str:
    """The commands that run inside the container. `wheel_names` are SeeSawML and its plugins."""
    # several nodes share their directories, and each of them installs the wheels
    site_packages = "${TMPDIR}/site-packages-${SLURM_NODEID:-0}"

    wheels: list[str] = []
    for wheel_name in wheel_names:
        wheels.append(f'"${{WORK}}/{wheel_name}"')

    quoted: list[str] = []
    for override in runtime_overrides:
        quoted.append(_quote_override(override))

    # `setup.sh` is not sourced on purpose: the image sets SEESAWML_DOCKER=1,
    # which sends it down an editable install into the read-only image
    command = f'echo "Installing {" ".join(wheel_names)}..."\n'
    command += (
        f"if ! uv pip install --system --no-deps --no-cache --target={site_packages} {' '.join(wheels)}; then\n"
        f'    echo "FATAL: could not install {" ".join(wheel_names)} into {site_packages}"\n'
        "    exit 1\n"
        "fi\n"
    )
    command += f"export PYTHONPATH={site_packages}:${{PYTHONPATH:-}}\n"

    for line in forwarded_exports():
        command += f"{line}\n"

    command += "python -m seesawml.utils.setup.run_setup\n\n"

    # a node can show GPUs that do not work
    command += (
        'if ! python -c "import torch; [torch.empty(1, device=i) for i in range(${SEESAWML_NPROC})]"; then\n'
        f'    echo "{WorkerSpec.broken_line}: the GPUs of $(hostname) do not work"\n'
        # several nodes share the directory
        f"    hostname -s >> {WorkerSpec.broken_name}\n"
        "    exit 1\n"
        "fi\n\n"
    )

    if subcommand == "chain":
        # one process, which gives every step its GPUs
        command += 'LAUNCHER="python -m seesawml.cli"\n\n'
        # else Lightning takes every slot of the job for a rank, and does not start the ranks of a step itself
        command += "export SLURM_JOB_NAME=interactive\n\n"
        # ARC stages it next to the configs
        command += f'mkdir -p "${{WORK}}/chain_config"\ncp "${{WORK}}/{tag}.yaml" "${{WORK}}/chain_config/"\n\n'
        quoted.append(f"--chain {tag}")
    else:
        command += 'if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then\n'
        # the first rank has to be on the first node, whose output is that of the job
        command += '    LAUNCHER="torchrun --nnodes=${SLURM_JOB_NUM_NODES} --node-rank=${SLURM_NODEID}"\n'
        command += '    LAUNCHER+=" --master-addr=${MASTER_ADDR} --master-port=29500"\n'
        command += '    LAUNCHER+=" --nproc-per-node=${SEESAWML_NPROC} -m seesawml.cli"\n'
        command += 'elif [ "${SEESAWML_NPROC}" -gt 1 ]; then\n'
        command += '    LAUNCHER="torchrun --standalone --nproc-per-node=${SEESAWML_NPROC} -m seesawml.cli"\n'
        command += "else\n"
        command += '    LAUNCHER="python -m seesawml.cli"\n'
        command += "fi\n\n"

    if subcommand in _RESUMABLE:
        quoted.append("--resume")

    if subcommand == "onnx-export":
        # its default is next to the checkpoint, which is outside of the results
        quoted.append('--output-dir "${ANALYSIS_ML_RESULTS_DIR}/onnx"')

    command += f'echo "Running seesawml {subcommand}"\n'
    command += f"${{LAUNCHER}} {cli_arguments(subcommand, tag, '${WORK}')} {' '.join(quoted)}".rstrip() + "\n"

    # without this the payload exits with the status of the echo below, so a run that
    # crashed still reaches ARC as a finished job and never resubmits
    command += "RC=$?\n"
    command += 'echo "Job done"\n'
    command += "exit ${RC}"

    return command


def _runtime_overrides(args: argparse.Namespace) -> list[str]:
    """Overrides resolved on the worker rather than at submit time.

    `experiment_config.devices` is one of them because the number of GPUs the
    batch system really gives is only known on the node.
    """
    if args.subcommand in TRAINING_SUBCOMMANDS and args.gpus > 0:
        return ["++experiment_config.devices=${SEESAWML_NPROC}"]

    return []


def _validate(args: argparse.Namespace) -> None:
    slots = _GPU_TYPES[args.gpu_type].slots
    if args.gpus not in slots:
        raise ValueError(f"--gpus is {args.gpus}, with --gpu-type {args.gpu_type} it can be one of {list(slots)}.")

    if args.gpu_type == "h100" and args.cpus is not None and args.cpus < slots[args.gpus]:
        raise ValueError(f"With --cpus {args.cpus} the job could end up on other nodes, it needs {slots[args.gpus]}.")

    if args.nodes < 1:
        raise ValueError(f"--nodes is {args.nodes}, a job needs one or more.")

    if args.nodes > 1 and (args.subcommand not in TRAINING_SUBCOMMANDS or args.gpus == 0):
        raise ValueError(f"`arc {args.subcommand}` with --gpus {args.gpus} runs on one node, leave out --nodes.")

    if not 1 <= args.priority <= 100:
        raise ValueError(f"--priority is {args.priority}, but ARC takes 1 to 100.")

    if walltime_seconds(args.walltime) < _SHORTEST_WALLTIME:
        raise ValueError(f"--walltime {args.walltime!r} leaves no time to run, a job needs 5 minutes for its end.")

    if args.total is not None and args.subcommand not in _RESUMABLE:
        raise ValueError(f"--total needs a command that can continue in the next job: {' or '.join(_RESUMABLE)}.")

    if args.total is not None and walltime_seconds(args.total) < walltime_seconds(args.walltime):
        raise ValueError(f"--total {args.total!r} is less than the --walltime of one job, {args.walltime!r}.")

    if args.subcommand == "chain" and args.chain is None:
        raise ValueError("`arc chain` needs --chain.")

    if args.chain is not None and args.subcommand not in ("train", "chain"):
        raise ValueError(f"`arc {args.subcommand}` takes no --chain.")

    if args.chain is not None and args.subcommand == "train" and args.tag is not None:
        raise ValueError("`arc train --chain` names every training after its step, leave out --tag.")

    if args.checkpoint is not None and not args.checkpoint.exists():
        raise FileNotFoundError(
            f"--checkpoint {args.checkpoint} does not exist. Point it at a local .ckpt file, it is "
            "staged into the job under its own name."
        )


def _check_steps(steps: list[Step], args: argparse.Namespace) -> None:
    for step in steps:
        if args.subcommand == "train" and (step.command != "train" or step.args):
            raise ValueError(f"Step {step.name} is not a plain training. `arc train --chain` takes no `args`.")

        if args.total is not None and step.command in ("train-kfold", "tune"):
            raise ValueError(
                f"Step {step.name} cannot use --total, `{step.command}` does not continue in the next job."
            )


def _dataset_files(args: argparse.Namespace) -> list[str]:
    """The names of the dataset files that a job stages."""
    if args.did is None:
        # an export reads only its checkpoint
        if args.subcommand != "onnx-export":
            raise ValueError("No dataset given, so the job has no data. Name one with --did.")

        return []

    names = rucio_file_names(args.did)
    logger.info(f"Staging {len(names)} file(s) from {args.did}")

    return names


def _write_job(
    submitter: ArcSubmitter,
    args: argparse.Namespace,
    tag: str | None,
    config_name: str,
    overrides: list[str],
    staged_names: list[str],
) -> JobSeries:
    """Write the files of a job to its directory."""
    run_name: str | None = None
    sources = ListConfig([])
    steps: list[Step] = []

    if args.subcommand == "chain":
        chain = read_chain(args.config_dir, args.chain, config_name, overrides)
        steps = chain.steps
        _check_steps(steps, args)
        default_tag = args.chain
    else:
        cfg = load_config(args.config_dir, config_name, overrides=overrides)
        if "dataset_config" in cfg:
            sources = cfg.dataset_config.sources

        if args.subcommand in TRAINING_SUBCOMMANDS:
            run_name = resolve_run_name(cfg)

        default_tag = run_name or f"seesawml_{args.subcommand}"

    tag = tag or default_tag
    if re.fullmatch(r"[\w.-]+", tag) is None:
        raise ValueError(f"The tag {tag!r} may only hold letters, digits, '_', '.' and '-'. Set another with --tag.")

    directory = submitter.directory / tag
    if submitter.exists(tag):
        raise FileExistsError(f"There are jobs with the tag {tag!r} in {directory}.")

    batch = directory / "batch"
    batch.mkdir(parents=True, exist_ok=True)

    walltime = walltime_seconds(args.walltime)
    handler = ArcHandler(
        batch_path=str(batch),
        walltime=walltime,
        gpus=args.gpus,
        nodes=args.nodes,
        needs_all_gpus=args.subcommand in _RESUMABLE,
    )

    gpu_type = _GPU_TYPES[args.gpu_type]
    slots = args.cpus or gpu_type.slots[args.gpus]

    # Slurm gets only the first 15 characters, and a job on a broken node finds its next one by the name
    handler["jobname"] = f"{TmpStager.make_tag(tag, 6)}_{tag}"
    handler["queue"] = "gpu" if args.gpus > 0 else "cpu"
    handler["count"] = slots * args.nodes
    handler["countpernode"] = slots
    handler["memory"] = args.memory
    handler["priority"] = args.priority

    # NULL switches off the site container, which is a read-only CVMFS image the
    # job cannot start on a GPU node
    handler.add_runtime_environment("ENV/SINGULARITY", "NULL")

    if args.gpus > 0 and args.gpu_type == "a100":
        # ENV/MULTIGPU is not needed, at Vega it asks for four GPUs whatever the number here is
        handler.add_runtime_environment("ENV/GPU", str(args.gpus))
    elif args.gpus > 0:
        # at Arnes the first gives one GPU and the second two
        handler.add_runtime_environment("ENV/GPU" if args.gpus == 1 else "ENV/MULTIGPU")
        if args.gpus > 2:
            # all GPUs of the node come with it
            handler["exclusiveexecution"] = "yes"

        if args.gpu_type == "v100":
            # only the nodes with a V100 have these CPUs
            handler.add_runtime_environment("ENV/ZEN2")

    image_url = args.image_url or f"{_IMAGES_URL}/{gpu_type.image}"
    handler.add_input(handler.worker_spec.image_name, image_url, cache=args.image_cache)

    for name in staged_names:
        scope = args.did.partition(":")[0]
        handler.add_input(name, f"{_RUCIO_REPLICAS_URL}/{scope}/{name}", cache=args.cache)

    if args.prepared:
        results_dir = os.environ.get("ANALYSIS_ML_RESULTS_DIR")
        if not results_dir:
            raise ValueError("ANALYSIS_ML_RESULTS_DIR is not set. Without it, pass --no-prepared.")

        prepared_path = handler.build_prepared_archive(results_dir, tag)
        commands = {step.command for step in steps} or {args.subcommand}
        if prepared_path is not None:
            handler.add_input(handler.worker_spec.prepared_name, str(prepared_path))
        elif commands & TRAINING_SUBCOMMANDS and "prepare" not in commands:
            raise ValueError(
                f"There are none of {', '.join(handler.worker_spec.prepared_dirs)} in {results_dir}. "
                "Run `seesawml prepare` first, or pass --no-prepared if the config needs none."
            )

    if args.checkpoint is not None:
        handler.add_input(args.checkpoint.name, str(args.checkpoint.resolve()))

        if args.subcommand in ("validate", "test", "onnx-export"):
            # in quotes, the names of the best checkpoints have a `=`
            path = f"{handler.worker_spec.job_dir}/{args.checkpoint.name}"
            overrides = [*overrides, f"++backbone_config.checkpoint.load='{path}'"]

    if args.subcommand == "chain":
        frozen_paths = freeze_chain(chain, args.config_dir, batch, tag, staged_names)
        overrides_on_worker: list[str] = []
    else:
        frozen_overrides = inject_trainer_overrides(args.subcommand, overrides, devices=None, num_nodes=args.nodes)
        frozen_paths = [freeze_resolved_config(args.config_dir, config_name, frozen_overrides, batch, tag, run_name)]
        overrides_on_worker = _runtime_overrides(args)
        # without a dataset the paths of the config stay
        if staged_names:
            overrides_on_worker.extend(data_path_overrides(sources, staged_names))

    for frozen_path in frozen_paths:
        handler.add_input(frozen_path.name, str(frozen_path))

    seesawml_dir = str(Path(os.path.dirname(os.path.abspath(__file__))).parents[2])

    # SeeSawML and the plugins, which register their backbones and commands through their entry points
    wheel_names: list[str] = []
    for source_dir in [seesawml_dir, *plugin_dirs()]:
        wheel_path = handler.build_wheel(source_dir)
        handler.add_input(wheel_path.name, str(wheel_path))
        wheel_names.append(wheel_path.name)

    payload = _build_payload(args.subcommand, tag, wheel_names, overrides_on_worker)
    handler.send_job(payload, directory / handler.worker_spec.results_name, tag)

    return JobSeries(
        tag=tag,
        walltime=walltime,
        jobs=1 if args.total is None else math.ceil(walltime_seconds(args.total) / walltime),
        clusters=args.cluster or list(gpu_type.clusters),
        steps=[step.name for step in steps],
    )


def _submit(submitter: ArcSubmitter, args: argparse.Namespace) -> None:
    _validate(args)

    if not args.config_dir:
        raise ValueError("arc needs --config-dir or ANALYSIS_ML_CONFIG_DIR.")

    requests: list[tuple[str | None, str, list[str]]] = [(args.tag, args.config_name, args.overrides)]
    if args.subcommand == "train" and args.chain is not None:
        steps = read_chain(args.config_dir, args.chain, args.config_name, args.overrides).steps
        _check_steps(steps, args)
        requests = [(step.name, step.config_name, step.overrides) for step in steps]

    if args.subcommand == "train-kfold":
        cfg = load_config(args.config_dir, args.config_name, overrides=args.overrides)
        folding = KFolding.from_config(cfg.dataset_config)
        if folding is None:
            raise ValueError("train-kfold needs a dataset_config.k_folding block naming n_folds.")

        run_name = resolve_run_name(cfg)
        requests = []
        for fold in range(folding.n_folds):
            overrides = [
                *args.overrides,
                f"++dataset_config.k_folding.current_fold={fold}",
                f"++experiment_config.run_name={fold_run_name(run_name, fold)}",
            ]
            requests.append((fold_run_name(args.tag or run_name, fold), args.config_name, overrides))

        # with jobs of its own, a fold is a training like any other
        args.subcommand = "train"

    staged_names = _dataset_files(args)

    all_series: list[JobSeries] = []
    for tag, config_name, overrides in requests:
        all_series.append(_write_job(submitter, args, tag, config_name, overrides, staged_names))

    if args.dry_run:
        logger.info("Nothing was submitted.")
        for series in all_series:
            cluster_flags = " ".join(f"-C {cluster}" for cluster in series.clusters)
            xrsl_path = submitter.directory / series.tag / "batch" / f"{series.tag}.xrsl"
            logger.opt(colors=True).info(f"Check it with:  <bold>arcsub -x {cluster_flags} {xrsl_path}</bold>")

        return None

    submitter.check_proxy(max(series.jobs * series.walltime for series in all_series))

    # all of them are known before the first one is sent, so `arc track` can send those that are missing
    for series in all_series:
        submitter.save(series)
        submitter.lock(series)

    for series in all_series:
        submitter.submit(series)

    _track(submitter, all_series)


def _track(submitter: ArcSubmitter, all_series: list[JobSeries]) -> None:
    try:
        submitter.track(all_series)
    except KeyboardInterrupt:
        logger.info("The jobs on the site go on. `seesawml arc track` fetches them and sends the next ones.")


def _manage(submitter: ArcSubmitter, args: argparse.Namespace) -> None:
    """Show, track, end or delete jobs that were sent before. Their tags are the positional arguments."""
    tags: list[str] = args.overrides
    if args.subcommand in ("kill", "clean") and not tags:
        raise ValueError(f"`arc {args.subcommand}` needs the tags of the jobs.")

    all_series = submitter.load(tags)

    if args.subcommand == "status":
        submitter.look(all_series)
        Console().print(submitter.table(all_series))
        return None

    if args.subcommand == "kill":
        for series in all_series:
            if series.is_open:
                submitter.kill(series)
            else:
                logger.info(f"{series.tag} has ended already: {series.state}.")

        return None

    if args.subcommand == "clean":
        for series in all_series:
            if series.is_open:
                logger.warning(f"{series.tag} is still {series.state}, end it first: seesawml arc kill {series.tag}")
            elif not submitter.lock(series):
                logger.warning(f"Another process still tracks {series.tag}, try again in a moment.")
            else:
                submitter.clean(series)

        return None

    tracked: list[JobSeries] = []
    for series in all_series:
        if not tags and not series.is_open:
            continue

        if not submitter.lock(series):
            logger.warning(f"Another process tracks {series.tag} already.")
            continue

        if tags:
            submitter.reopen(series, None if args.total is None else walltime_seconds(args.total))

        tracked.append(series)

    if not tracked:
        logger.info("There are no jobs to track.")
        return None

    submitter.check_proxy(max((series.jobs - series.job + 1) * series.walltime for series in tracked))
    _track(submitter, tracked)


def _arc_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    base_dir = os.environ.get("ANALYSIS_ML_OUTPUT_DIR")
    if not base_dir:
        raise RuntimeError("ANALYSIS_ML_OUTPUT_DIR is not set; cannot stage arc job.")

    submitter = ArcSubmitter(Path(base_dir) / "arc", args.poll)

    if args.subcommand in ("status", "track", "kill", "clean"):
        _manage(submitter, args)
    else:
        _submit(submitter, args)


arc = Command(
    name="arc",
    help=(
        "Submit a `seesawml <subcommand>` as an ARC job to Vega or Arnes, and look after it with\n"
        "`status`, `track`, `kill` and `clean`.\n"
        "Docs: https://seesawml.docs.cern.ch/start/arc/ and https://doc.vega.izum.si/arc/."
    ),
    add_args=_arc_add_args,
    run=_arc_run,
    needs_config=False,
)
