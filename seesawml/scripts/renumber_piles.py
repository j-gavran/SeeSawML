import argparse
import os
import re
from pathlib import Path

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger

# the pile reader takes the index off the basename, so a pile can only ever be
# called p<index>.hdf5
_PILE_PATTERN = re.compile(r"p(\d+)\.hdf5")

# renaming happens in two passes through this suffix, so a new index that is
# still in use as an old one cannot overwrite anything
_TEMPORARY_SUFFIX = ".renumbering"


def _renumber_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "directories",
        nargs="+",
        type=Path,
        help="Directories to renumber, in the order the indices should run.",
    )
    parser.add_argument(
        "--start",
        default=0,
        type=int,
        help="Index the first pile of the first directory gets.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be renamed and change nothing.",
    )


def pile_files(directory: Path) -> list[Path]:
    """The `p<index>.hdf5` files of `directory`, ordered by index."""
    numbered: list[tuple[int, Path]] = []

    for entry in directory.iterdir():
        match = _PILE_PATTERN.fullmatch(entry.name)
        if match is None:
            continue

        numbered.append((int(match.group(1)), entry))

    numbered.sort()

    ordered: list[Path] = []
    for _, path in numbered:
        ordered.append(path)

    return ordered


def plan_renumbering(directories: list[Path], start: int) -> tuple[list[tuple[Path, Path]], dict[Path, range]]:
    """Work out the rename of every pile, and the index range each directory ends up with."""
    renames: list[tuple[Path, Path]] = []
    ranges: dict[Path, range] = {}
    next_index = start

    for directory in directories:
        if not directory.is_dir():
            raise NotADirectoryError(f"{directory} is not a directory.")

        files = pile_files(directory)
        if not files:
            raise RuntimeError(f"{directory} holds no p<index>.hdf5 file. Point it at a directory of piles.")

        ranges[directory] = range(next_index, next_index + len(files))

        for source in files:
            destination = directory / f"p{next_index}.hdf5"
            if source != destination:
                renames.append((source, destination))

            next_index += 1

    return renames, ranges


def apply_renumbering(renames: list[tuple[Path, Path]]) -> None:
    """Rename every pile, through a temporary name so nothing is overwritten."""
    for _, destination in renames:
        if destination.exists():
            temporary = destination.with_name(destination.name + _TEMPORARY_SUFFIX)
            if temporary.exists():
                raise FileExistsError(
                    f"{temporary} is left over from an interrupted run. Remove it, or rename it back, before retrying."
                )

    for source, destination in renames:
        os.rename(source, source.with_name(source.name + _TEMPORARY_SUFFIX))

    for source, destination in renames:
        os.rename(source.with_name(source.name + _TEMPORARY_SUFFIX), destination)


def _renumber_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    renames, ranges = plan_renumbering(args.directories, args.start)

    for directory, index_range in ranges.items():
        logger.info(f"{directory}: p{index_range.start} to p{index_range.stop - 1} ({len(index_range)} piles)")

    stage_split = ", ".join(f"{directory.name}: {len(index_range)}" for directory, index_range in ranges.items())
    logger.info(f"Matching stage_split_piles: {{{stage_split}}}")

    if not renames:
        logger.info("Every pile is already numbered this way, nothing to do.")
        return

    if args.dry_run:
        width = max((len(source.name) for source, _ in renames[:10]), default=0)
        lines = [f"Nothing was renamed. Drop --dry-run to rename {len(renames)} file(s):"]
        for source, destination in renames[:10]:
            lines.append(f"  {source.name:<{width}} -> {destination.name}  (in {source.parent})")

        if len(renames) > 10:
            lines.append(f"  ... and {len(renames) - 10} more")

        logger.info("\n".join(lines))
        return

    apply_renumbering(renames)
    logger.info(f"Renamed {len(renames)} file(s).")


renumber_piles = Command(
    name="renumber-piles",
    help="Renumber HDF5 piles so that several directories share one continuous index.",
    add_args=_renumber_add_args,
    run=_renumber_run,
    needs_config=False,
)
