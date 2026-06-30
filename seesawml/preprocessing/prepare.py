import argparse
import logging

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.preprocessing.dataset_scaling import _scale_run
from seesawml.preprocessing.quantiles import _quantiles_run
from seesawml.preprocessing.weights import _add_weights_args, _weights_run


def _prepare_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    """Run the full preprocessing pipeline in one shot: scale, then weights, then quantiles."""
    steps = (
        ("scale", "fitting feature scalers", _scale_run),
        ("weights", "computing class and MC weights", _weights_run),
        ("quantiles", "fitting quantile bins", _quantiles_run),
    )

    failed: list[str] = []
    for i, (name, desc, run) in enumerate(steps, start=1):
        logging.info(f"[bold cyan]Step {i}/{len(steps)} - {desc} ({name}).[/bold cyan]")
        try:
            run(cfg, args)
        except Exception:
            failed.append(name)
            logging.exception(f"[red]Step {name!r} failed - continuing with the next step.[/red]")

    if failed:
        raise RuntimeError(f"prepare: {len(failed)}/{len(steps)} step(s) failed: {failed}.")

    logging.info("[green]Prepare: done.[/green]")


def _add_prepare_args(parser: argparse.ArgumentParser) -> None:
    _add_weights_args(parser)


prepare = Command(
    name="prepare",
    help="Run the full preprocessing pipeline: scale, weights, and quantiles in sequence.",
    run=_prepare_run,
    add_args=_add_prepare_args,
)
