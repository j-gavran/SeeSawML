import argparse
import sys
from pathlib import Path

from omegaconf import DictConfig, open_dict

from seesawml.configuration import Configuration
from seesawml.utils.helpers import load_config, write_resolved_config

# subcommands whose Trainer reads `experiment_config` and resolves a run_name
TRAINING_SUBCOMMANDS = frozenset({"train", "validate", "test"})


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


def recover_log_level_flag() -> list[str]:
    """Recover the top-level `--log-level` flag the parent CLI consumed before
    dispatching to `condor`/`slurm`, so the worker logs at the same level.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--log-level", default=None)
    parsed, _ = pre.parse_known_args(sys.argv[1:])

    if parsed.log_level is not None:
        return ["--log-level", parsed.log_level]

    return []
