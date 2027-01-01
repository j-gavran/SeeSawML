import argparse

from omegaconf import DictConfig

from seesawml.commands import Command
from seesawml.models.autoregressive.generation.codebook import _codebook_run
from seesawml.preprocessing.dataset_scaling import _scale_run
from seesawml.preprocessing.quantiles import _quantiles_run
from seesawml.preprocessing.weights import _add_weights_args, _weights_run
from seesawml.utils.logging import logger


def _prepare_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    """Run the full preprocessing pipeline in one shot: scale, weights, quantiles, then the codebook."""
    steps = (
        ("scale", "fitting feature scalers", _scale_run),
        ("weights", "computing class and MC weights", _weights_run),
        ("quantiles", "fitting quantile bins", _quantiles_run),
        ("codebook", "fitting the codebook of ART", _codebook_run),
    )

    failed: list[str] = []
    for i, (name, desc, run) in enumerate(steps, start=1):
        logger.opt(colors=True).info(f"<bold><cyan>Step {i}/{len(steps)} - {desc} ({name}).</cyan></bold>")
        try:
            run(cfg, args)
        except Exception:  # noqa: BLE001 - raised below once every step ran
            failed.append(name)
            logger.opt(colors=True).exception(f"<red>Step {name!r} failed - continuing with the next step.</red>")

    if failed:
        raise RuntimeError(f"prepare: {len(failed)}/{len(steps)} step(s) failed: {failed}.")

    logger.opt(colors=True).info("<green>Prepare: done.</green>")


def _add_prepare_args(parser: argparse.ArgumentParser) -> None:
    _add_weights_args(parser)


prepare = Command(
    name="prepare",
    help="Run the full preprocessing pipeline: scale, weights, quantiles and the codebook in sequence.",
    run=_prepare_run,
    add_args=_add_prepare_args,
)
