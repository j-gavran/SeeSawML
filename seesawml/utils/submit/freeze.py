import argparse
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


def check_sources_take_glob(sources: ListConfig) -> None:
    """Raise at submit time what would only fail on the worker, after the wait in the queue."""
    for index, source in enumerate(sources):
        data = source.get("data", None) or {}
        for key in ("stage_paths", "folds_path"):
            if data.get(key, None) is not None:
                raise ValueError(
                    f"Source {index} sets data.{key}, so it cannot read one glob for all stages. "
                    "Name the staged files in the config and pass --keep-data-paths."
                )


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
    devices: int | None,
    num_nodes: int | None,
) -> list[str]:
    """Add the Trainer overrides that describe the allocation, unless the caller
    set them. `None` leaves a key out, which is what a scheduler that only knows
    its allocation on the worker needs.
    """
    if subcommand not in TRAINING_SUBCOMMANDS:
        return overrides

    keys = {o.split("=", 1)[0] for o in overrides if "=" in o}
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
