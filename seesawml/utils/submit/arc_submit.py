import argparse
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from omegaconf import DictConfig, ListConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger
from seesawml.utils.setup.run_setup import forwarded_exports, plugin_dirs
from seesawml.utils.submit.arc_handler import IMAGE_NAME, PREPARED_DIRS, PREPARED_NAME, ArcDriver, ArcHandler
from seesawml.utils.submit.chain import add_steps_arg, freeze_chain, read_chain
from seesawml.utils.submit.freeze import (
    TRAINING_SUBCOMMANDS,
    check_sources_take_glob,
    cli_arguments,
    freeze_resolved_config,
    inject_trainer_overrides,
    parse_bind_entries,
    resolve_run_name,
)

_DEFAULT_CLUSTERS = (
    "arc01.vega.izum.si",
    "arc02.vega.izum.si",
    "arc03.vega.izum.si",
    "arc04.vega.izum.si",
)
_DEFAULT_IMAGE_URL = "davs://dcache.sling.si:2880/atlas/jan/containers/seesawml.sif"
_RUCIO_REPLICAS_URL = "rucio://rucio-lb-prod.cern.ch/replicas"

# 32 slots gives one A100 and 32 cores
_SLOTS_ONE_GPU = 32
# 64 slots asks for the whole node, which is what ENV/MULTIGPU needs
_SLOTS_WHOLE_NODE = 64
_GPUS_PER_NODE = 4

# pile files are p0.hdf5, p1.hdf5 and so on, so they need ordering by number
# an upload to rucio puts the folders in front, `0L_Run2.fold_0.p0.hdf5`
_PILE_PATTERN = re.compile(r"(?:.*\.)?p(\d+)\.hdf5")


def _arc_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "subcommand",
        type=str,
        help="seesawml subcommand to run on the worker.",
    )
    add_steps_arg(parser, required=False)
    parser.add_argument(
        "-t",
        "--tag",
        default=None,
        type=str,
        help="ARC job name (default: seesawml_<subcommand>).",
    )
    parser.add_argument(
        "-C",
        "--cluster",
        default=None,
        action="append",
        help="ARC computing element to submit to (repeatable). ARC selects between the ones given. "
        f"Default: {', '.join(_DEFAULT_CLUSTERS)}.",
    )
    parser.add_argument(
        "-q",
        "--queue",
        default=None,
        type=str,
        help="Queue on the computing element (default: 'gpu', or 'cpu' when --gpus is 0).",
    )
    parser.add_argument(
        "-g",
        "--gpus",
        default=1,
        type=int,
        help="GPUs to ask for. The site gives 1 by default. Use 0 for a CPU job.",
    )
    parser.add_argument(
        "-c",
        "--cpus",
        default=None,
        type=int,
        help=f"Slots to request. count and countpernode are set to this, so everything lands on "
        f"one node. Default: {_SLOTS_ONE_GPU} for one GPU, {_SLOTS_WHOLE_NODE} (a whole node) for more.",
    )
    parser.add_argument(
        "--walltime",
        default="24 hours",
        type=str,
        help="Walltime with a unit, for example '24 hours' or 'PT24H'. A bare number means minutes.",
    )
    parser.add_argument(
        "--memory",
        default=8000,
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
        "--disk",
        default=None,
        type=int,
        help="Session directory scratch in MB (default: whatever the node offers).",
    )
    parser.add_argument(
        "--image-url",
        default=_DEFAULT_IMAGE_URL,
        type=str,
        help=f"Container image URL, staged as {IMAGE_NAME}. Upload it once with arccp. Default: {_DEFAULT_IMAGE_URL}.",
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
        "--file-list",
        default=None,
        type=Path,
        help="Text file with one file name per line, staged instead of asking rucio. "
        "Use it when rucio is not on PATH. --did is still needed, for the scope.",
    )
    parser.add_argument(
        "--max-files",
        default=None,
        type=int,
        help="Stage only the first N files of the dataset. HDF5 piles are ordered by the index in "
        "p<i>.hdf5, anything else by name. For piles, keep it above data.num_workers and above "
        "every stage_split_piles entry.",
    )
    parser.add_argument(
        "--data-glob",
        default=None,
        type=str,
        help="Pattern the worker points every source's data.paths at, resolved in the session "
        "directory. Taken from the extension the staged files share when not given, so ROOT trees "
        "and HDF5 piles both work without naming it.",
    )
    parser.add_argument(
        "--keep-data-paths",
        action="store_true",
        help="Do not rewrite data.paths on the worker. Use it when the config already names files the job can reach.",
    )
    parser.add_argument(
        "--prepared",
        action="store_true",
        help=f"Carry {', '.join(PREPARED_DIRS)} from $ANALYSIS_ML_RESULTS_DIR into the job, so "
        "training reuses the scalers and weights fitted earlier instead of fitting them again.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        type=Path,
        help="Local checkpoint staged into the job. Needed by validate/test/onnx-export, whose "
        "session directory starts empty.",
    )
    parser.add_argument(
        "-i",
        "--input",
        default=None,
        action="append",
        help="Extra file to stage, as TARGET=SOURCE (repeatable). TARGET must be flat.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        action="append",
        help="Extra file to bring back from the session directory (repeatable). Must be flat.",
    )
    parser.add_argument(
        "-b",
        "--bind",
        default=None,
        action="append",
        help="Extra path to bind into the container, as SRC[:DST] (repeatable). /cvmfs, /exa5 and "
        "/ceph are bound already, because the staged inputs are symlinks into them.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        type=Path,
        help="Where arcget writes <arcid>/ (default: $ANALYSIS_ML_OUTPUT_DIR/arc/out).",
    )
    parser.add_argument(
        "--poll",
        default=30,
        type=int,
        help="Seconds between arcstat calls.",
    )
    parser.add_argument(
        "--max-resubmit",
        default=0,
        type=int,
        help="How many times a failed job is submitted again before giving up.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the job files and stop. Nothing is submitted.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Submit and exit, instead of following the job to the end.",
    )


def rucio_file_names(did: str) -> list[str]:
    """List the file names of a rucio dataset, without their scope."""
    scope, separator, _ = did.partition(":")
    if not separator:
        raise ValueError(f"--did {did!r} is not a rucio DID. Write it as <scope>:<name>.")

    if shutil.which("rucio") is None:
        raise RuntimeError(
            f"rucio is not on PATH. Run `setupATLAS && lsetup rucio`, or list the files once with "
            f"`rucio list-files {did}` and pass that file with --file-list."
        )

    result = subprocess.run(["rucio", "list-files", did], capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"`rucio list-files {did}` exited {result.returncode}:\n{result.stderr}")

    # match the scope prefix rather than a column, the table format changes between rucio releases
    pattern = re.compile(rf"{re.escape(scope)}:(\S+)")
    names: list[str] = []
    seen: set[str] = set()

    for line in result.stdout.splitlines():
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


def read_file_list(path: Path) -> list[str]:
    """Read one file name per line, skipping blanks and comments."""
    names: list[str] = []

    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        names.append(stripped)

    if not names:
        raise RuntimeError(f"--file-list {path} holds no file name.")

    return names


def select_files(names: list[str], max_files: int | None) -> list[str]:
    """Order the dataset files and keep the first `max_files`.

    HDF5 piles are ordered by the index in `p<i>.hdf5`, so `p2` comes before
    `p10`. Any other dataset is ordered by name.
    """
    numbered: list[tuple[int, str]] = []
    for name in names:
        match = _PILE_PATTERN.fullmatch(name)
        if match is None:
            numbered = []
            break

        numbered.append((int(match.group(1)), name))

    if numbered:
        numbered.sort()
        ordered: list[str] = []
        for _, name in numbered:
            ordered.append(name)
    else:
        ordered = sorted(names)

    if max_files is None:
        return ordered

    return ordered[:max_files]


def data_glob(names: list[str], explicit: str | None) -> str:
    """The pattern the worker points `data.paths` at.

    Taken from the extension the staged files share, so a ROOT dataset and a set
    of HDF5 piles both work without being named.
    """
    if explicit is not None:
        return explicit

    suffixes = {Path(name).suffix for name in names}
    if len(suffixes) == 1:
        return f"*{suffixes.pop()}"

    return "*"


def check_data_glob(glob: str, staged_names: list[str], staged_targets: list[str]) -> None:
    """Refuse a data glob that also matches something the job stages for itself."""
    dataset = set(staged_names)
    caught: list[str] = []

    for target in staged_targets:
        if target in dataset:
            continue

        if fnmatch.fnmatch(target, glob):
            caught.append(target)

    if caught:
        raise ValueError(f"--data-glob {glob!r} also matches {', '.join(sorted(caught))}.")


def _quote_override(override: str) -> str:
    """Single-quote an override that bash would otherwise expand as a glob."""
    for character in ("*", "?", "["):
        if character in override:
            return f"'{override}'"

    return override


def _build_payload(subcommand: str, tag: str, wheel_names: list[str], runtime_overrides: list[str]) -> str:
    """The commands that run inside the container. `wheel_names` are SeeSawML and its plugins."""
    site_packages = "${TMPDIR}/site-packages"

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

    if subcommand == "chain":
        # one process, which gives every step a GPU
        command += 'LAUNCHER="python -m seesawml.cli"\n\n'
        quoted.append(f'--steps "${{WORK}}/{tag}.yaml"')
    else:
        command += 'if [ "${SEESAWML_NPROC}" -gt 1 ]; then\n'
        command += '    LAUNCHER="torchrun --standalone --nproc-per-node=${SEESAWML_NPROC} -m seesawml.cli"\n'
        command += "else\n"
        command += '    LAUNCHER="python -m seesawml.cli"\n'
        command += "fi\n\n"

    command += f'echo "Running seesawml {subcommand}"\n'
    command += f"${{LAUNCHER}} {cli_arguments(subcommand, tag, '${WORK}')} {' '.join(quoted)}".rstrip() + "\n"

    # without this the payload exits with the status of the echo below, so a run that
    # crashed still reaches ARC as a finished job and never resubmits
    command += "RC=$?\n"
    command += 'echo "Job done"\n'
    command += "exit ${RC}"

    return command


def _runtime_overrides(args: argparse.Namespace, sources: int, glob: str) -> list[str]:
    """Overrides resolved on the worker rather than at submit time.

    `experiment_config.devices` is one of them because the number of GPUs the
    batch system really gives is only known on the node.
    """
    overrides: list[str] = []

    if args.subcommand in TRAINING_SUBCOMMANDS and args.gpus > 0:
        overrides.append("++experiment_config.devices=${SEESAWML_NPROC}")

    if args.keep_data_paths:
        return overrides

    for index in range(sources):
        overrides.append(f"++dataset_config.sources.{index}.data.paths=[{glob}]")

    return overrides


def _validate(args: argparse.Namespace) -> None:
    if args.gpus < 0:
        raise ValueError(f"--gpus is {args.gpus}, it cannot be negative. Use 0 with --queue cpu for a CPU job.")

    if args.gpus > _GPUS_PER_NODE:
        raise ValueError(
            f"--gpus is {args.gpus}, but a Vega GPU node holds {_GPUS_PER_NODE} A100 cards and "
            "ENV/MULTIGPU cannot reach past one node."
        )

    if args.max_resubmit < 0:
        raise ValueError(f"--max-resubmit is {args.max_resubmit}, it cannot be negative.")

    if not 1 <= args.priority <= 100:
        raise ValueError(f"--priority is {args.priority}, but ARC takes 1 to 100.")

    if args.walltime.strip().isdigit():
        raise ValueError(
            f"--walltime {args.walltime!r} is a bare number, which xRSL reads as minutes. "
            "Write a unit, for example '24 hours' or 'PT24H'."
        )

    if (args.subcommand == "chain") != (args.steps is not None):
        raise ValueError("`arc chain` needs --steps, and no other subcommand takes it.")

    if args.file_list is not None and args.did is None:
        raise ValueError("--file-list needs --did as well, because the rucio URL is built from the scope.")

    if args.checkpoint is not None and not args.checkpoint.exists():
        raise FileNotFoundError(
            f"--checkpoint {args.checkpoint} does not exist. Point it at a local .ckpt file, it is "
            "staged into the job under its own name."
        )


def _stage_dataset(handler: ArcHandler, args: argparse.Namespace) -> list[str]:
    """Add one input per dataset file and return the names that were staged."""
    if args.did is None:
        return []

    scope, _, _ = args.did.partition(":")

    if args.file_list is not None:
        names = read_file_list(args.file_list)
    else:
        names = rucio_file_names(args.did)

    names = select_files(names, args.max_files)

    for name in names:
        handler.add_input(name, f"{_RUCIO_REPLICAS_URL}/{scope}/{name}", cache=args.cache)

    logger.info(f"Staging {len(names)} file(s) from {args.did}")

    return names


def _arc_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    _validate(args)

    base_dir = os.environ.get("ANALYSIS_ML_OUTPUT_DIR")
    if not base_dir:
        raise RuntimeError("ANALYSIS_ML_OUTPUT_DIR is not set; cannot stage arc job.")

    config_dir = getattr(args, "config_dir", None)
    config_name = getattr(args, "config_name", None)
    if not config_dir or not config_name:
        raise RuntimeError("config_dir/config_name are not set on the parsed args.")

    batch_dir = Path(base_dir) / "arc"
    batch_path = batch_dir / "batch"
    log_path = batch_dir / "batch_logs"
    frozen_dir = batch_dir / "frozen_configs"
    out_dir = args.out_dir or batch_dir / "out"

    for directory in (batch_path, log_path, frozen_dir, out_dir):
        directory.mkdir(parents=True, exist_ok=True)

    handler = ArcHandler(
        batch_path=str(batch_path),
        log_path=str(log_path),
        base_dir=base_dir,
        gpus=args.gpus,
        binds=parse_bind_entries(args.bind),
    )

    if args.cpus is not None:
        slots = args.cpus
    elif args.gpus > 1:
        slots = _SLOTS_WHOLE_NODE
    else:
        slots = _SLOTS_ONE_GPU

    run_name = resolve_run_name(cfg) if args.subcommand in TRAINING_SUBCOMMANDS else None
    tag = args.tag or run_name or f"seesawml_{args.subcommand}"

    handler["jobname"] = tag
    handler["queue"] = args.queue or ("gpu" if args.gpus > 0 else "cpu")
    handler["count"] = slots
    handler["countpernode"] = slots
    handler["walltime"] = args.walltime
    handler["memory"] = args.memory
    handler["priority"] = args.priority
    handler["disk"] = args.disk

    # NULL switches off the site container, which is a read-only CVMFS image the
    # job cannot start on a GPU node
    handler.add_runtime_environment("ENV/SINGULARITY", "NULL")

    if args.gpus > 0:
        handler.add_runtime_environment("ENV/GPU", str(args.gpus))

    if args.gpus > 1:
        handler.add_runtime_environment("ENV/MULTIGPU")

    handler.add_input(IMAGE_NAME, args.image_url, cache=args.image_cache)
    staged_names = _stage_dataset(handler, args)

    if args.prepared:
        results_dir = os.environ.get("ANALYSIS_ML_RESULTS_DIR")
        if not results_dir:
            raise ValueError("--prepared needs ANALYSIS_ML_RESULTS_DIR, which is not set.")

        prepared_path = handler.build_prepared_archive(results_dir, tag)
        if prepared_path is None:
            raise ValueError(f"--prepared found none of {', '.join(PREPARED_DIRS)} in {results_dir}.")

        handler.add_input(PREPARED_NAME, str(prepared_path))

    if args.checkpoint is not None:
        handler.add_input(args.checkpoint.name, str(args.checkpoint.resolve()))

    for entry in args.input or []:
        target, separator, source = entry.partition("=")
        if not separator:
            raise ValueError(
                f"--input {entry!r} is not TARGET=SOURCE. Example: --input warmstart.ckpt=/data/runs/best.ckpt"
            )

        handler.add_input(target, str(Path(source).resolve()))

    for name in args.output or []:
        handler.add_output(name)

    if not staged_names and not args.keep_data_paths:
        raise ValueError("No dataset given, so the worker has nothing to point data.paths at.")

    forwarded_args: list[str] = list(getattr(args, "overrides", None) or [])
    glob = data_glob(staged_names, args.data_glob)

    if args.subcommand == "chain":
        chain = read_chain(args.steps, config_name, forwarded_args)
        frozen_paths = freeze_chain(chain, config_dir, frozen_dir, tag, None if args.keep_data_paths else glob)
        overrides_on_worker: list[str] = []
    else:
        overrides = inject_trainer_overrides(args.subcommand, forwarded_args, devices=None, num_nodes=1)
        frozen_paths = [freeze_resolved_config(config_dir, config_name, overrides, frozen_dir, tag, run_name)]
        sources = cfg.dataset_config.sources if "dataset_config" in cfg else ListConfig([])
        if not args.keep_data_paths:
            check_sources_take_glob(sources)

        overrides_on_worker = _runtime_overrides(args, len(sources), glob)

    for frozen_path in frozen_paths:
        handler.add_input(frozen_path.name, str(frozen_path))

    seesawml_dir = str(Path(os.path.dirname(os.path.abspath(__file__))).parents[2])

    # SeeSawML and the plugins, which register their backbones and commands through their entry points
    wheel_names: list[str] = []
    for source_dir in [seesawml_dir, *plugin_dirs()]:
        wheel_path = handler.build_wheel(source_dir)
        handler.add_input(wheel_path.name, str(wheel_path))
        wheel_names.append(wheel_path.name)

    if not args.keep_data_paths:
        check_data_glob(glob, staged_names, handler.staged_targets())

    payload = _build_payload(args.subcommand, tag, wheel_names, overrides_on_worker)

    logger.info(f"Staging `{args.subcommand}` as tag {tag!r} (frozen config: {frozen_paths[0]})")
    xrsl_path = handler.send_job(payload, tag)

    joblist = batch_path / f"{tag}.joblist"
    clusters = args.cluster or list(_DEFAULT_CLUSTERS)
    driver = ArcDriver(
        clusters=clusters,
        out_dir=str(out_dir),
        joblist=str(joblist),
        max_resubmit=args.max_resubmit,
        poll_interval=args.poll,
    )

    if args.dry_run:
        logger.info("Nothing was submitted.")
        cluster_flags = " ".join(f"-C {cluster}" for cluster in clusters)
        logger.opt(colors=True).info(f"Check it with:   <bold>arcsub -x {cluster_flags} {xrsl_path}</bold>")
        logger.opt(colors=True).info(f"Submit it with:  <bold>arcsub {cluster_flags} -j {joblist} {xrsl_path}</bold>")
        return

    if args.no_wait:
        job_id = driver.submit(xrsl_path)
        logger.info(f"Submitted {job_id}")
        driver.log_follow_commands(job_id)
        return

    driver.run(xrsl_path)


arc = Command(
    name="arc",
    help=(
        "Submit a `seesawml <subcommand>` as an ARC job on the Vega queue.\n"
        "Docs: https://seesawml.docs.cern.ch/start/arc/ and https://doc.vega.izum.si/arc/."
    ),
    add_args=_arc_add_args,
    run=_arc_run,
)
