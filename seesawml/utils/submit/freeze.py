import argparse
import fnmatch
import sys
from pathlib import Path

from omegaconf import DictConfig, ListConfig, open_dict

from seesawml.configuration import Configuration
from seesawml.utils.helpers import load_config, write_resolved_config

# subcommands whose Trainer reads `experiment_config` and resolves a run_name
TRAINING_SUBCOMMANDS = frozenset({"train", "train-kfold", "validate", "test"})


def resolve_run_name(cfg: DictConfig) -> str:
    """Resolve the run name once, at submit time."""
    return Configuration.from_omegaconf(cfg).set_run_name()


def freeze_resolved_config(
    config_dir: str,
    config_name: str,
    overrides: list[str],
    frozen_dir: str | Path,
    tag: str,
    run_name: str | None = None,
) -> Path:
    """Re-compose the config with `overrides` baked in and write a self-contained
    snapshot to `<frozen_dir>/<tag>.yaml`.
    """
    frozen_cfg = load_config(config_dir, config_name, overrides=overrides)

    if run_name is not None:
        with open_dict(frozen_cfg):
            frozen_cfg.experiment_config.run_name = run_name

    return write_resolved_config(frozen_cfg, Path(frozen_dir) / f"{tag}.yaml")


def data_path_overrides(sources: ListConfig, dataset_files: list[str]) -> list[str]:
    """Let the sources read the files of the dataset, which are all in the working directory of the job.

    A source that names its files without a directory keeps the names, any other one reads all files. What cannot work
    raises at submit time, and not on the worker after the wait in the queue.
    """
    suffixes = sorted({Path(name).suffix for name in dataset_files})
    overrides: list[str] = []
    for index, source in enumerate(sources):
        data = source.get("data", None) or {}

        patterns: list[str] = []
        for entry in (data.get("paths"), data.get("folds_path"), *(data.get("stage_paths") or {}).values()):
            if entry is not None:
                patterns.extend([entry] if isinstance(entry, str) else entry)

        if patterns and not any("/" in pattern for pattern in patterns):
            for pattern in patterns:
                if not fnmatch.filter(dataset_files, pattern.replace("{fold}", "*")):
                    raise ValueError(f"Source {index} reads {pattern!r}, but the dataset has no such file.")

            continue

        for key in ("stage_paths", "folds_path"):
            if data.get(key, None) is not None:
                raise ValueError(
                    f"Source {index} sets data.{key} with a directory, which the job does not have. "
                    "Name the files of the dataset instead, without a directory."
                )

        if len(sources) > 1:
            raise ValueError(
                f"Source {index} would also read the files of the other sources. "
                "Name the files it reads instead, without a directory."
            )

        # the job has files of its own next to those of the dataset, so the pattern needs the extension
        if len(suffixes) > 1:
            raise ValueError(
                f"Source {index} would read all {' and '.join(suffixes)} files of the dataset. "
                "Name the files it reads instead, without a directory."
            )

        overrides.append(f"++dataset_config.sources.{index}.data.paths=[*{suffixes[0]}]")

    return overrides


def recover_log_level_flag() -> list[str]:
    """Recover the top-level `--log-level` flag the parent CLI consumed before
    dispatching to `arc`/`condor`/`slurm`, so the worker logs at the same level.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--log-level", default=None)
    parsed, _ = pre.parse_known_args(sys.argv[1:])

    if parsed.log_level is not None:
        return ["--log-level", parsed.log_level]

    return []


def cli_arguments(subcommand: str, tag: str, config_dir: str | Path) -> str:
    """Build the `seesawml.cli` arguments a worker runs, without the launcher."""
    log_flag = " ".join(recover_log_level_flag())
    config_flags = f'--config-dir "{config_dir}" --config-name {tag}'

    return " ".join(part for part in (config_flags, log_flag, subcommand) if part)


def inject_trainer_overrides(
    subcommand: str,
    overrides: list[str],
    devices: int | str | None,
    num_nodes: int | None,
) -> list[str]:
    """Add the Trainer overrides that describe the allocation, unless the caller
    set them. `None` leaves a key out, which is what a scheduler that only knows
    its allocation on the worker needs.
    """
    if subcommand not in TRAINING_SUBCOMMANDS:
        return overrides

    keys = {o.split("=", 1)[0].lstrip("+") for o in overrides if "=" in o}
    injected = list(overrides)

    if devices is not None and "experiment_config.devices" not in keys:
        injected.append(f"++experiment_config.devices={devices}")

    if num_nodes is not None and "experiment_config.num_nodes" not in keys:
        injected.append(f"++experiment_config.num_nodes={num_nodes}")

    return injected


def parse_bind_entries(entries: list[str] | None) -> list[tuple[str, str]]:
    """Turn `SRC[:DST]` strings into (source, destination) pairs. Without a
    destination the path keeps its name inside the container.
    """
    binds: list[tuple[str, str]] = []

    for entry in entries or []:
        source, _, destination = entry.partition(":")
        binds.append((source, destination or source))

    return binds
