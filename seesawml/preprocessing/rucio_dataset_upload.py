import argparse
import glob
from pathlib import Path

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger
from seesawml.utils.rucio_utils import check_did_name, did_names, fill_dataset, run_rucio, total_size, user_scope


def flat_names(data_dir: Path, prefix: str) -> dict[str, Path]:
    """Name every HDF5 file below `data_dir` after its folders, `0L/fold_0/p0.hdf5` is `<prefix>.0L.fold_0.p0.hdf5`."""
    files: dict[str, Path] = {}
    # unlike `Path.rglob`, this also goes into linked folders
    for path in sorted(map(Path, glob.glob(f"{glob.escape(str(data_dir))}/**/*.hdf5", recursive=True))):
        name = ".".join([prefix, *path.relative_to(data_dir).parts])
        check_did_name(name)

        if name in files:
            raise ValueError(f"{files[name]} and {path} have the same flat name {name!r}.")

        files[name] = path

    if not files:
        raise FileNotFoundError(f"No HDF5 file in {data_dir}.")

    return files


def describe_folders(files: dict[str, Path], data_dir: Path) -> str:
    """One line per folder with its number of files and the flat name of its first one."""
    folders: dict[Path, list[str]] = {}
    for name, path in files.items():
        folders.setdefault(path.parent, []).append(name)

    lines = ""
    for folder, names in folders.items():
        lines += f"\n  {folder.relative_to(data_dir)}: {len(names)} files, {names[0]}"

    return lines


def _rucio_dataset_upload_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory of the HDF5 files, with all its subdirectories.",
    )
    parser.add_argument(
        "-t",
        "--tag",
        type=str,
        required=True,
        help="Name of the data, e.g. <name>.v<version>, the dataset is user.<account>.<tag>.r<revision>.hdf5.",
    )
    parser.add_argument(
        "-r",
        "--revision",
        type=int,
        required=True,
        help="Revision of the data. A rucio name can not be used again, so changed files need a new one.",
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
        help="Show the dataset and the names of the files, upload nothing.",
    )


def _rucio_dataset_upload_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    scope = user_scope(args.dry_run)

    prefix = f"{args.tag}.r{args.revision}"
    dataset = f"{scope}.{prefix}.hdf5"
    check_did_name(dataset)

    files = flat_names(args.data_dir, prefix)
    logger.info(
        f"Dataset {scope}:{dataset}: {len(files)} files, {total_size(files) / 1e9:.1f} GB"
        f"{describe_folders(files, args.data_dir)}"
    )

    if args.dry_run:
        return None

    existing = did_names(run_rucio("list-dids", "--short", f"{scope}:{dataset}"), scope)
    fill_dataset(scope, dataset, files, args.rse, exists=dataset in existing)

    logger.info(f"Uploaded to {scope}:{dataset}. Use it in a job with `seesawml arc ... --did {scope}:{dataset}`.")


rucio_dataset_upload = Command(
    name="rucio-dataset-upload",
    help="Upload the HDF5 files of a directory to rucio as one dataset, with their folders in the file names.\n",
    add_args=_rucio_dataset_upload_add_args,
    run=_rucio_dataset_upload_run,
    needs_config=False,
)
