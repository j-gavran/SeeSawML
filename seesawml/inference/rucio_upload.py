import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from seesawml.commands import Command
from seesawml.utils.logging import logger

# the DID name pattern of the ATLAS rucio policy
_DID_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,250}")


@dataclass
class TrainingRun:
    """A run directory of `seesawml train`, the checkpoint chosen from it and its exported metrics.

    A run without k-folding has `fold` 0 and `n_folds` 1. k-folding needs at least 2 folds.
    """

    path: Path
    experiment: str
    sources: list[str]
    fold: int
    n_folds: int
    checkpoint: Path
    metrics: Path | None


@dataclass
class OnnxExport:
    """An exported ONNX file and the source, its label and the fold from its metadata file."""

    path: Path
    metadata_path: Path
    source_name: str
    source_label: str
    fold: int
    n_folds: int


@dataclass
class ModelDataset:
    """The rucio dataset of one revision of a model, the container of the model, and the files keyed by DID name."""

    container: str
    name: str
    files: dict[str, Path]


def choose_checkpoint(run_dir: Path, training: DictConfig, choice: str) -> Path:
    """Return the `best` or the `last` checkpoint of a run directory."""
    if choice == "last":
        last = run_dir / "last.ckpt"
        if not last.is_file():
            raise FileNotFoundError(f"No last.ckpt in {run_dir}.")

        return last

    # the monitor and the file name of the ModelCheckpoint in training, see `get_callbacks`
    monitor = str(training.get("monitor", "val_metrics/loss"))
    monitor_mode = str(training.get("monitor_mode", "min"))
    pattern = re.compile(rf"_step=(\d+)_{re.escape(monitor.replace('/', '_'))}=(.+)\.ckpt$")

    candidates: list[tuple[float, int, Path]] = []
    for path in run_dir.glob("*.ckpt"):
        match = pattern.search(path.name)
        if match is None:
            continue

        value = float(match.group(2))
        if monitor_mode == "max":
            value = -value

        candidates.append((value, int(match.group(1)), path))

    if not candidates:
        raise FileNotFoundError(f"No checkpoint with a {monitor} value in {run_dir}.")

    # the earliest step wins a tie
    return min(candidates)[2]


def read_run(run_dir: Path, choice: str) -> TrainingRun:
    """Read the experiment, the fold and the sources of a run from its `config.yaml`, and choose its checkpoint."""
    config = OmegaConf.load(run_dir / "config.yaml")

    fold, n_folds = 0, 1
    k_folding = config.dataset_config.get("k_folding")
    if k_folding is not None:
        fold, n_folds = int(k_folding.current_fold), int(k_folding.n_folds)

    sources: list[str] = []
    for source in config.dataset_config.sources:
        sources.append(str(source.name))

    metrics: Path | None = None
    if (run_dir / "metrics.csv").is_file():
        metrics = run_dir / "metrics.csv"
    else:
        logger.warning(f"{run_dir.name} has no metrics.csv, it is uploaded without its metrics.")

    return TrainingRun(
        path=run_dir,
        experiment=str(config.experiment_config.experiment_name),
        sources=sources,
        fold=fold,
        n_folds=n_folds,
        checkpoint=choose_checkpoint(run_dir, config.training_config.training, choice),
        metrics=metrics,
    )


def read_export(path: Path) -> OnnxExport:
    """Read the source, its label and the fold of an ONNX file from the metadata file next to it."""
    metadata_path = path.with_name(f"{path.stem}_metadata.json")
    with metadata_path.open() as f:
        metadata = json.load(f)

    return OnnxExport(
        path=path,
        metadata_path=metadata_path,
        source_name=str(metadata["source_name"]),
        source_label=str(metadata["source_label"]),
        fold=int(metadata.get("fold", 0)),
        n_folds=int(metadata.get("n_folds", 1)),
    )


def check_folds(experiment: str, runs: list[TrainingRun], exports: list[OnnxExport]) -> None:
    """Check that the runs and the ONNX files of one model hold each fold exactly once."""
    n_folds = runs[0].n_folds
    folds = list(range(n_folds))

    run_folds: list[int] = []
    for run in runs:
        if run.n_folds != n_folds:
            raise ValueError(f"The runs of {experiment} disagree on n_folds: {run.path.name} has {run.n_folds}.")

        run_folds.append(run.fold)

    if sorted(run_folds) != folds:
        raise ValueError(f"The runs of {experiment} hold the folds {sorted(run_folds)}, not {folds}.")

    source_folds: dict[str, list[int]] = {}
    for export in exports:
        if export.n_folds != n_folds:
            raise ValueError(
                f"{export.path.name} has n_folds {export.n_folds}, the runs of {experiment} have {n_folds}."
            )

        if export.source_name not in source_folds:
            source_folds[export.source_name] = []

        source_folds[export.source_name].append(export.fold)

    for source_name, export_folds in source_folds.items():
        if sorted(export_folds) != folds:
            raise ValueError(
                f"The ONNX files of {experiment} for {source_name} hold the folds {sorted(export_folds)}, not {folds}."
            )


def collect_models(exports: list[OnnxExport], runs: list[TrainingRun]) -> dict[str, dict[str, Path]]:
    """Match each ONNX file to its run, check the folds and list the files of each model by experiment.

    An ONNX file belongs to the run with its source and fold. A run gives `fold<k>.ckpt`, `.yaml` and `.csv`, an ONNX
    file `<label>.fold<k>.onnx` and `_metadata.json`. The local file names are not used.
    """
    run_exports: dict[Path, list[OnnxExport]] = {}
    for run in runs:
        run_exports[run.path] = []

    for export in exports:
        matches: list[str] = []
        for run in runs:
            if export.source_name in run.sources and export.fold == run.fold:
                run_exports[run.path].append(export)
                matches.append(run.path.name)

        if len(matches) != 1:
            raise ValueError(
                f"{export.path.name} ({export.source_name}, fold {export.fold}) matches {len(matches)} runs "
                f"{matches}, it must match one."
            )

    experiment_runs: dict[str, list[TrainingRun]] = {}
    for run in runs:
        if exports and not run_exports[run.path]:
            raise ValueError(f"No ONNX file belongs to the run {run.path.name}.")

        if run.experiment not in experiment_runs:
            experiment_runs[run.experiment] = []

        experiment_runs[run.experiment].append(run)

    models: dict[str, dict[str, Path]] = {}
    for experiment, model_runs in experiment_runs.items():
        model_exports: list[OnnxExport] = []
        for run in model_runs:
            model_exports.extend(run_exports[run.path])

        # each fold once and each source and fold once
        check_folds(experiment, model_runs, model_exports)

        files: dict[str, Path] = {}
        for run in model_runs:
            files[f"fold{run.fold}.ckpt"] = run.checkpoint
            files[f"fold{run.fold}.yaml"] = run.path / "config.yaml"

            if run.metrics is not None:
                files[f"fold{run.fold}.csv"] = run.metrics

            for export in run_exports[run.path]:
                onnx_name = f"{export.source_label}.fold{export.fold}.onnx"

                # two sources with one label would overwrite each other's files
                if onnx_name in files:
                    raise ValueError(f"Two ONNX files of {experiment} have the label {export.source_label!r}.")

                files[onnx_name] = export.path
                files[f"{export.source_label}.fold{export.fold}_metadata.json"] = export.metadata_path

        models[experiment] = files

    return models


def check_did_name(name: str) -> None:
    """Raise if `name` is not a valid rucio name on ATLAS."""
    if _DID_NAME_PATTERN.fullmatch(name) is None or len(name) > 240:
        raise ValueError(f"{name!r} is not a valid rucio name.")


def model_datasets(container: str, revision: int, models: dict[str, dict[str, Path]]) -> list[ModelDataset]:
    """Name the container of each model in the tag container, its dataset of this revision and its files."""
    check_did_name(container)

    datasets: list[ModelDataset] = []
    for experiment, files in models.items():
        model_container = f"{container}.{experiment}"
        dataset = ModelDataset(container=model_container, name=f"{model_container}.r{revision}", files={})
        check_did_name(dataset.name)

        for name, path in files.items():
            did_name = f"{dataset.name}.{name}"
            check_did_name(did_name)
            dataset.files[did_name] = path

        datasets.append(dataset)

    return datasets


def rucio_environment() -> dict[str, str] | None:
    """Return the environment for `rucio`, with the gfal2 of the host python if `lsetup rucio` brings its own."""
    if "/emi/" not in os.environ.get("LD_LIBRARY_PATH", ""):
        return None

    site_packages = Path(sysconfig.get_path("platlib", vars={"platbase": sys.base_prefix, "base": sys.base_prefix}))
    if not any(site_packages.glob("gfal2*.so")):
        return None

    env = dict(os.environ)
    for name in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        kept: list[str] = []
        for entry in env.get(name, "").split(":"):
            if "/emi/" not in entry and "/xrootd/" not in entry:
                kept.append(entry)

        env[name] = ":".join(kept)

    env.pop("GFAL_PLUGIN_DIR", None)
    env.pop("GFAL_CONFIG_DIR", None)
    env["RUCIO_PYTHONBIN"] = f"{sys.base_prefix}/bin/python{sys.version_info.major}.{sys.version_info.minor}"

    return env


def run_rucio(*args: str) -> str:
    """Run a `rucio` command and return what it prints."""
    result = subprocess.run(
        ["rucio", *args],
        capture_output=True,
        text=True,
        timeout=300,
        env=rucio_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(f"`rucio {' '.join(args)}` exited {result.returncode}:\n{result.stderr}")

    return result.stdout


def did_names(output: str, scope: str) -> list[str]:
    """Return the names of the `<scope>:<name>` DIDs that start the lines of a `--short` listing."""
    names: list[str] = []
    for line in output.splitlines():
        if line.startswith(f"{scope}:"):
            names.append(line.strip().removeprefix(f"{scope}:"))

    return names


def container_content(scope: str, name: str, existing: list[str]) -> list[str]:
    """Return the names in a container, and add the container if it does not exist yet."""
    if name not in existing:
        run_rucio("add-container", f"{scope}:{name}")
        return []

    return did_names(run_rucio("list-content", "--short", f"{scope}:{name}"), scope)


def did_is_open(did: str) -> bool:
    """Return whether a dataset is open, from the `open:` line of `rucio stat`."""
    match = re.search(r"^open:\s+(True|False)\s*$", run_rucio("stat", did), re.MULTILINE)
    if match is None:
        raise RuntimeError(f"`rucio stat {did}` prints no open: line.")

    return match.group(1) == "True"


def upload_files(scope: str, did: str, rse: str, files: dict[str, Path]) -> None:
    """Upload files into a dataset under their DID names."""
    with tempfile.TemporaryDirectory() as staging:
        # rucio names a file after its path, `--name` takes only one file
        links: list[str] = []
        for name, path in files.items():
            link = Path(staging) / name
            link.symlink_to(path.resolve())
            links.append(str(link))

        command = ["rucio", "upload", "--rse", rse, "--scope", scope, "--register-after-upload", did, *links]
        result = subprocess.run(
            command,
            check=False,
            env=rucio_environment(),
        )

    if result.returncode != 0:
        raise RuntimeError(f"`rucio upload` exited {result.returncode} for {did}. Run the command again to continue.")


def upload_dataset(
    scope: str, container: str, dataset: ModelDataset, rse: str, existing: list[str], models: list[str]
) -> None:
    """Upload the files that a dataset does not hold yet, close it and attach it to the container of its model."""
    did = f"{scope}:{dataset.name}"

    # `rucio upload` fails on a file it already holds, and leaves a file it cannot attach to a closed dataset
    # without a rule, so check what the dataset holds first
    is_open = True
    present: list[str] = []
    if dataset.name in existing:
        is_open = did_is_open(did)
        present = did_names(run_rucio("list-content", "--short", did), scope)

    missing: dict[str, Path] = {}
    for name, path in dataset.files.items():
        if name not in present:
            missing[name] = path

    if missing and not is_open:
        raise RuntimeError(f"{did} is closed without {len(missing)} of its files. Use a new --revision.")

    if missing:
        logger.info(f"Uploading {len(missing)} of {len(dataset.files)} files to {did}.")
        upload_files(scope, did, rse, missing)
    else:
        logger.info(f"{did} holds all its files.")

    if is_open:
        run_rucio("close", did)

    revisions = container_content(scope, dataset.container, existing)
    if dataset.container not in models:
        run_rucio("attach", f"{scope}:{container}", f"{scope}:{dataset.container}")

    # attached last, so the container of a model only lists complete revisions
    if dataset.name not in revisions:
        run_rucio("attach", f"{scope}:{dataset.container}", did)


def _rucio_model_upload_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--onnx",
        nargs="+",
        type=Path,
        default=[],
        help="ONNX files to upload, each with its <name>_metadata.json next to it. Leave out for checkpoints only.",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        type=Path,
        required=True,
        help="Run directories to upload, each with its config.yaml.",
    )
    parser.add_argument(
        "--checkpoint",
        choices=["best", "last"],
        default="best",
        help="The checkpoint of a run: the best monitored value of the top-k files, or last.ckpt (default: best).",
    )
    parser.add_argument(
        "-t",
        "--tag",
        type=str,
        required=True,
        help="Release name, e.g. <name>.v<version>, the container is user.<account>.SeeSawML.<tag>.",
    )
    parser.add_argument(
        "-r",
        "--revision",
        type=int,
        required=True,
        help="Revision of the models, a dataset is user.<account>.SeeSawML.<tag>.<experiment>.r<revision>.",
    )
    parser.add_argument(
        "--rse",
        type=str,
        required=True,
        help="Storage that receives the files, e.g. SIGNET_LOCALGROUPDISK.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the datasets and the files, upload nothing.",
    )


def _rucio_model_upload_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    account = os.environ.get("RUCIO_ACCOUNT")
    if not account:
        raise RuntimeError("RUCIO_ACCOUNT is not set. Run `setupATLAS && lsetup rucio` with a valid grid proxy.")

    if not args.dry_run and shutil.which("rucio") is None:
        raise RuntimeError("rucio is not on PATH. Run `setupATLAS && lsetup rucio` with a valid grid proxy.")

    runs: list[TrainingRun] = []
    found = f"Found {len(args.checkpoints)} {args.checkpoint} checkpoints:"
    for run_dir in args.checkpoints:
        run = read_run(run_dir, args.checkpoint)
        found += f"\n  {run.path.name}: {run.checkpoint.name}"
        runs.append(run)

    logger.info(found)

    exports: list[OnnxExport] = []
    for path in args.onnx:
        exports.append(read_export(path))

    scope = f"user.{account}"
    container = f"{scope}.SeeSawML.{args.tag}"
    datasets = model_datasets(container, args.revision, collect_models(exports, runs))

    logger.info(f"Container {scope}:{container}")
    for dataset in datasets:
        size = 0
        for path in dataset.files.values():
            size += path.stat().st_size

        logger.info(f"Container {scope}:{dataset.container}")
        logger.info(f"Dataset {scope}:{dataset.name}: {len(dataset.files)} files, {size / 1e6:.1f} MB")

        if args.dry_run:
            for name in dataset.files:
                logger.info(f"  {name}")

    if args.dry_run:
        return None

    # one listing finds the containers and the datasets of the tag
    existing = did_names(run_rucio("list-dids", "--short", f"{scope}:{container}*"), scope)
    models = container_content(scope, container, existing)

    for dataset in datasets:
        upload_dataset(scope, container, dataset, args.rse, existing, models)

    logger.info(f"Uploaded to {scope}:{container}. Fetch a model with `rucio download {scope}:{datasets[0].name}`.")


rucio_model_upload = Command(
    name="rucio-model-upload",
    help="Upload checkpoints, configs and ONNX models to rucio, one dataset per model and revision.\n",
    add_args=_rucio_model_upload_add_args,
    run=_rucio_model_upload_run,
    needs_config=False,
)
