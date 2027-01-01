import argparse
import copy
import gc
from pathlib import Path
from types import ModuleType
from typing import Any

import lightning as L
import optuna
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf, open_dict
from optuna_integration import PyTorchLightningPruningCallback

from seesawml.commands import Command
from seesawml.configuration import Configuration
from seesawml.training.train import _fit
from seesawml.training.tuning import suggest_to_config, validate_tune_config, variants_to_config
from seesawml.utils.logging import logger

SQLITE_PREFIX = "sqlite:///"


def trial_run_name(base_run_name: str, trial_number: int) -> str:
    """The run name of one trial. It keeps the trials of one study apart on disk."""
    return f"{base_run_name}_trial{trial_number}"


def _trial_config(cfg: DictConfig, base_run_name: str, trial_number: int) -> DictConfig:
    """A copy of `cfg` with the sampled hyperparameters of `trial_number`, under its own run name."""
    trial_cfg = copy.deepcopy(cfg)

    with open_dict(trial_cfg):
        trial_cfg.experiment_config.run_name = trial_run_name(base_run_name, trial_number)
        # each trial checkpoints into its own directory, which `setup_dirs` derives from the run name
        if trial_cfg.backbone_config.get("checkpoint", None) is not None:
            trial_cfg.backbone_config.checkpoint.save_path = None

        # a trial has to end for the study to move on, so the budget of the study wins over the schedule
        max_epochs = trial_cfg.tune_config.get("max_epochs", None)
        if max_epochs is not None:
            trial_cfg.training_config.training.epochs = int(max_epochs)
            trial_cfg.training_config.training.max_epochs = int(max_epochs)

    return trial_cfg


def _study_component(module: ModuleType, spec: Any, kind: str) -> Any:
    """Build the optuna `kind` that `spec` names: a class name, or a `name` with its arguments."""
    kwargs: dict[str, Any] = {}

    if isinstance(spec, str):
        name = spec
    else:
        params = OmegaConf.to_container(spec, resolve=True)
        if not isinstance(params, dict) or "name" not in params:
            raise ValueError(
                f"tune_config.{kind} is {spec}, it takes the name of a class or a mapping with a `name` key "
                f"and the arguments of that class."
            )

        name = str(params.pop("name"))
        kwargs = {str(key): value for key, value in params.items()}

    if not hasattr(module, name):
        raise ValueError(
            f"tune_config.{kind} is {name!r}, which {module.__name__} does not have. "
            f"Available: {sorted(n for n in dir(module) if n.endswith(kind.capitalize()))}."
        )

    return getattr(module, name)(**kwargs)


def _build_study(tune_conf: DictConfig) -> optuna.Study:
    """Create (or load) the optuna study `tune_config` describes."""
    storage = tune_conf.get("storage", None)
    if storage is not None and str(storage).startswith(SQLITE_PREFIX):
        # optuna does not create the directory of the database file itself
        Path(str(storage)[len(SQLITE_PREFIX) :]).parent.mkdir(parents=True, exist_ok=True)

    sampler = _study_component(optuna.samplers, tune_conf.get("sampler", "TPESampler"), "sampler")

    pruner_spec = tune_conf.get("pruner", None)
    if pruner_spec is None:
        pruner = optuna.pruners.NopPruner()
    else:
        pruner = _study_component(optuna.pruners, pruner_spec, "pruner")

    direction = str(tune_conf.get("direction", "minimize"))
    if direction not in ("minimize", "maximize"):
        raise ValueError(f"tune_config.direction is {direction!r}, it takes minimize or maximize.")

    study = optuna.create_study(
        study_name=str(tune_conf.study_name),
        storage=None if storage is None else str(storage),
        sampler=sampler,
        pruner=pruner,
        direction=optuna.study.StudyDirection[direction.upper()],
        load_if_exists=True,  # a second process on another GPU joins this study instead of starting its own
    )

    logger.info(
        f"Study {study.study_name}: {direction} {tune_conf.monitor} with {type(sampler).__name__} "
        f"and {type(pruner).__name__}, storage {storage}."
    )

    return study


def _objective_value(trainer: L.Trainer, monitor: str) -> float:
    """The best monitored score of a finished trial."""
    for callback in trainer.checkpoint_callbacks:
        if not isinstance(callback, ModelCheckpoint):
            continue

        if callback.monitor == monitor and callback.best_model_score is not None:
            return float(callback.best_model_score)

    # no monitored checkpoint wrote a score, so fall back to the last logged value
    metric = trainer.callback_metrics.get(monitor, None)
    if metric is None:
        raise RuntimeError(
            f"tune_config.monitor is {monitor!r}, which the run never logged, so the trial has no value to "
            f"report. Logged metrics: {sorted(trainer.callback_metrics)}. Point `monitor` at one of them."
        )

    return float(metric)


def _tune_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    tune_conf = cfg.get("tune_config", None)
    if tune_conf is None:
        raise ValueError("`seesawml tune` needs a tune_config group.")

    validate_tune_config(tune_conf)

    monitor = str(tune_conf.monitor)
    prune = tune_conf.get("pruner", None) is not None
    study = _build_study(tune_conf)

    # resolved once, so every trial of one study shares a timestamp and sorts together
    base_run_name = Configuration.from_omegaconf(cfg).set_run_name()

    def objective(trial: optuna.trial.Trial) -> float:
        trial_cfg = _trial_config(cfg, base_run_name, trial.number)

        # the variants first, so a hyperparameter writing to the same key wins
        variants_to_config(trial_cfg, trial)
        suggest_to_config(trial_cfg, trial)

        # the pruning callback reports the monitored metric at every validation and raises TrialPruned
        pruning_callback = PyTorchLightningPruningCallback(trial, monitor=monitor) if prune else None
        extra_callbacks: list[L.Callback] = [] if pruning_callback is None else [pruning_callback]

        logger.info(f"Trial {trial.number}: run {trial_run_name(base_run_name, trial.number)}.")

        try:
            trainer = _fit(trial_cfg, args, extra_callbacks)

            if pruning_callback is not None:
                # under DDP the pruning decision only reaches this process here, a no-op otherwise
                pruning_callback.check_pruned()

            return _objective_value(trainer, monitor)
        finally:
            # the next trial compiles a new model
            torch._dynamo.reset()

            # free the model and trainer of this trial
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    study.optimize(
        objective,
        n_trials=int(tune_conf.n_trials),
        timeout=None if tune_conf.get("timeout", None) is None else float(tune_conf.timeout),
        # one trial failing (an OOM, a sampled combination the model rejects) must not cost the trials after it
        catch=(Exception,),
    )

    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    logger.info(f"Study {study.study_name}: {len(completed)} of {len(study.trials)} trials completed.")

    if not completed:
        raise RuntimeError(f"No trial of study {study.study_name} completed.")

    best = study.best_trial
    logger.opt(colors=True).info(f"<bold><green>Best trial {best.number}: {monitor} = {best.value}.</green></bold>")

    for key, value in best.params.items():
        logger.info(f"  {key} = {value}")


tune = Command(
    name="tune",
    help="Run an optuna study over the `tune_config` hyperparameters, one training run per trial.",
    run=_tune_run,
)
