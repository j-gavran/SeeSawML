import argparse
import copy
import gc

import torch
from omegaconf import DictConfig, open_dict

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.training.train import _train_run
from seesawml.utils.k_folding import KFolding, add_folds_arg, parse_folds
from seesawml.utils.logging import logger


def fold_run_name(base_run_name: str, fold: int) -> str:
    """The run name of one fold. It keeps the folds of one rotation apart on disk."""
    return f"{base_run_name}_fold{fold}"


def _fold_config(cfg: DictConfig, base_run_name: str, fold: int) -> DictConfig:
    """A copy of `cfg` that trains `fold`, under its own run name."""
    fold_cfg = copy.deepcopy(cfg)

    with open_dict(fold_cfg):
        fold_cfg.dataset_config.k_folding.current_fold = fold
        fold_cfg.experiment_config.run_name = fold_run_name(base_run_name, fold)
        # each fold checkpoints into its own directory, which `setup_dirs` derives from the run name
        if fold_cfg.backbone_config.get("checkpoint", None) is not None:
            fold_cfg.backbone_config.checkpoint.save_path = None

    return fold_cfg


def _train_kfold_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    folding = KFolding.from_config(cfg.dataset_config)
    if folding is None:
        raise ValueError("train-kfold needs a dataset_config.k_folding block naming n_folds.")

    folds = parse_folds(getattr(args, "folds", None), folding.n_folds)

    # resolved once, so every fold of one rotation shares a timestamp and sorts together
    base_run_name = Configuration.from_omegaconf(cfg).set_run_name()

    logger.info(f"Training {len(folds)} of {folding.n_folds} folds as {base_run_name}_fold<k>: {folds}.")

    trained: list[int] = []
    failed: dict[int, str] = {}

    for fold in folds:
        logger.info(f"Fold {fold} of {folding.n_folds}: run {fold_run_name(base_run_name, fold)}.")

        try:
            _train_run(_fold_config(cfg, base_run_name, fold), args)
            trained.append(fold)
        except Exception as e:
            # one fold failing must not cost the folds that come after it
            logger.exception(f"Fold {fold} failed: {e}")
            failed[fold] = str(e)

        # the next fold compiles a new model
        torch._dynamo.reset()

        # free the model and trainer of this fold
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"Trained folds {trained} of {folding.n_folds}.")

    if failed:
        raise RuntimeError(
            f"{len(failed)} of {len(folds)} folds failed: {sorted(failed)}. The folds that trained are "
            f"{trained}. Repeat the rest with --folds {','.join(str(f) for f in sorted(failed))}."
        )


train_kfold = Command(
    name="train-kfold",
    help="Train one model for each fold of `dataset_config.k_folding`.",
    add_args=add_folds_arg,
    run=_train_kfold_run,
)
