import argparse
import os
import shutil
from pathlib import Path

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.utils.logging import logger

TEMPLATES_DIR = Path(__file__).parent / "templates"

# flat sets up a DNN on event-level branches, jagged a ParticleTransformer on objects
FORMATS = ("flat", "jagged")


def write_templates(config_dir: Path, data_format: str) -> list[Path]:
    """Copy the `data_format` template configs into `config_dir` with a `_<data_format>` suffix, and the shared
    template configs without one."""
    if data_format not in FORMATS:
        raise ValueError(f"Format {data_format!r} is not one of {FORMATS}.")

    written: list[Path] = []

    # the templates of `common` are the same for every format, so both formats share one copy
    for root, suffix in ((TEMPLATES_DIR / "common", ""), (TEMPLATES_DIR / data_format, f"_{data_format}")):
        for template in sorted(root.rglob("*.yaml")):
            relative = template.relative_to(root)
            destination = config_dir / relative.parent / f"{relative.stem}{suffix}.yaml"
            if destination.exists():
                logger.warning(f"{destination} exists, not overwritten.")
                continue

            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(template, destination)
            written.append(destination)

    return written


def _first_time_setup_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Directory to write the configs to. Default: $ANALYSIS_ML_CONFIG_DIR.",
    )
    parser.add_argument(
        "--format",
        choices=FORMATS,
        required=True,
        help="flat: a DNN on event-level branches. jagged: a ParticleTransformer on objects.",
    )


def _first_time_setup_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    config_dir = args.dir or os.environ.get("ANALYSIS_ML_CONFIG_DIR", None)
    if not config_dir:
        raise ValueError("ANALYSIS_ML_CONFIG_DIR is not set. Source the setup script or pass --dir.")

    written = write_templates(Path(config_dir), args.format)

    for path in written:
        logger.info(f"Wrote {path}.")

    logger.info(
        "Replace each `???` in the new files, then check the config with "
        f"`seesawml --config-name config_{args.format} yaml-config --save-path config_resolved.yaml`. "
        "For more information, see the documentation: https://seesawml.docs.cern.ch/."
    )


first_time_setup = Command(
    name="first-time-setup",
    help="Write the required config files of a new analysis, with `???` for the values to fill in.",
    add_args=_first_time_setup_add_args,
    run=_first_time_setup_run,
    needs_config=False,
)
