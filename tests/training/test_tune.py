"""Unit tests for the `seesawml tune` study loop, with the training run stubbed out."""

import argparse
from types import SimpleNamespace
from typing import Any

import optuna
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf
from seesawml.training import tune as tune_module
from seesawml.training.tune import _build_study, _objective_value, _tune_run


def _checkpoint(monitor: str, best_model_score: float | None) -> ModelCheckpoint:
    """The monitored `ModelCheckpoint` of a finished run, with its best score filled in."""
    callback = ModelCheckpoint(monitor=monitor)
    callback.best_model_score = None if best_model_score is None else torch.tensor(best_model_score)
    return callback


def _trainer(checkpoint_callbacks: list[ModelCheckpoint], callback_metrics: dict[str, float]) -> Any:
    """A stand-in for the fitted trainer, carrying the two attributes `_objective_value` reads."""
    return SimpleNamespace(checkpoint_callbacks=checkpoint_callbacks, callback_metrics=callback_metrics)


MONITOR = "val_metrics/loss"


def _cfg(n_trials: int = 3) -> DictConfig:
    """The groups `_tune_run` touches. Everything the stubbed `_fit` would read is left out."""
    return OmegaConf.create(
        {
            "experiment_config": {"experiment_name": "tune_test", "run_name": "study", "seed": 0},
            "dataset_config": {"name": "tune_test"},
            "backbone_config": {
                "backbone": {"model": "DNN", "depth": 6},
                "checkpoint": {"save_path": "/somewhere/else", "load": None},
            },
            "features_config": {},
            "tasks_config": {},
            "trackers_config": {},
            "training_config": {"training": {"optimizer": {"optimizer_params": {"lr": 3.0e-4}}}},
            "tune_config": {
                "study_name": "tune_test",
                "storage": None,  # in-memory, the test must not write a database
                "direction": "minimize",
                "monitor": MONITOR,
                "sampler": "RandomSampler",
                "pruner": None,
                "n_trials": n_trials,
                "timeout": None,
                "hyperparameters": {
                    "lr": {
                        "suggest": "float",
                        "low": 1.0e-5,
                        "high": 1.0e-2,
                        "log": True,
                        "targets": ["training_config.training.optimizer.optimizer_params.lr"],
                    }
                },
            },
        }
    )


@pytest.fixture(autouse=True)
def _quiet_optuna() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def _stub_fit(scores: list[float], seen: list[DictConfig]) -> Any:
    """A `_fit` that records the config of each trial and reports the next score."""

    def fit(cfg: DictConfig, args: argparse.Namespace, extra_callbacks: list[Any] | None = None) -> Any:
        seen.append(cfg)
        score = scores[len(seen) - 1]
        return _trainer([_checkpoint(MONITOR, score)], {})

    return fit


def test_missing_tune_config_raises() -> None:
    cfg = _cfg()
    del cfg.tune_config

    with pytest.raises(ValueError, match="needs a tune_config group"):
        _tune_run(cfg, argparse.Namespace())


def test_every_trial_runs_under_its_own_run_name(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DictConfig] = []
    monkeypatch.setattr(tune_module, "_fit", _stub_fit([0.5, 0.3, 0.4], seen))

    _tune_run(_cfg(n_trials=3), argparse.Namespace())

    assert len(seen) == 3
    assert [cfg.experiment_config.run_name for cfg in seen] == ["study_trial0", "study_trial1", "study_trial2"]

    # each trial checkpoints into its own directory, which `setup_dirs` derives from the run name
    assert all(cfg.backbone_config.checkpoint.save_path is None for cfg in seen)


def test_sampled_value_reaches_the_training_config(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DictConfig] = []
    monkeypatch.setattr(tune_module, "_fit", _stub_fit([0.5, 0.3], seen))

    cfg = _cfg(n_trials=2)
    _tune_run(cfg, argparse.Namespace())

    sampled = [trial_cfg.training_config.training.optimizer.optimizer_params.lr for trial_cfg in seen]
    assert all(1.0e-5 <= lr <= 1.0e-2 for lr in sampled)
    assert len(set(sampled)) == 2  # the sampler moved between trials

    # the study config itself is untouched, only the per-trial copies carry the suggestions
    assert cfg.training_config.training.optimizer.optimizer_params.lr == 3.0e-4


def test_a_failed_trial_does_not_stop_the_study(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DictConfig] = []
    stub = _stub_fit([0.5, 0.3, 0.4], seen)

    def fit(cfg: DictConfig, args: argparse.Namespace, extra_callbacks: list[Any] | None = None) -> Any:
        if len(seen) == 0:
            seen.append(cfg)
            raise RuntimeError("CUDA out of memory")
        return stub(cfg, args, extra_callbacks)

    monkeypatch.setattr(tune_module, "_fit", fit)

    _tune_run(_cfg(n_trials=3), argparse.Namespace())

    assert len(seen) == 3


def test_all_trials_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def fit(cfg: DictConfig, args: argparse.Namespace, extra_callbacks: list[Any] | None = None) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(tune_module, "_fit", fit)

    with pytest.raises(RuntimeError, match="No trial of study"):
        _tune_run(_cfg(n_trials=2), argparse.Namespace())


def test_pruning_callback_is_added_when_a_pruner_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    callbacks_seen: list[list[Any]] = []

    def fit(cfg: DictConfig, args: argparse.Namespace, extra_callbacks: list[Any] | None = None) -> Any:
        callbacks_seen.append(list(extra_callbacks or []))
        return _trainer([_checkpoint(MONITOR, 0.5)], {})

    monkeypatch.setattr(tune_module, "_fit", fit)

    cfg = _cfg(n_trials=1)
    cfg.tune_config.pruner = "MedianPruner"
    _tune_run(cfg, argparse.Namespace())

    assert len(callbacks_seen[0]) == 1


def test_no_pruning_callback_without_a_pruner(monkeypatch: pytest.MonkeyPatch) -> None:
    callbacks_seen: list[list[Any]] = []

    def fit(cfg: DictConfig, args: argparse.Namespace, extra_callbacks: list[Any] | None = None) -> Any:
        callbacks_seen.append(list(extra_callbacks or []))
        return _trainer([_checkpoint(MONITOR, 0.5)], {})

    monkeypatch.setattr(tune_module, "_fit", fit)

    _tune_run(_cfg(n_trials=1), argparse.Namespace())

    assert callbacks_seen[0] == []


def test_unknown_sampler_raises() -> None:
    cfg = _cfg()
    cfg.tune_config.sampler = "NoSuchSampler"

    with pytest.raises(ValueError, match=r"optuna.samplers does not have"):
        _tune_run(cfg, argparse.Namespace())


def test_sampler_and_pruner_take_arguments() -> None:
    cfg = _cfg()
    cfg.tune_config.sampler = {"name": "TPESampler", "seed": 7, "n_startup_trials": 3}
    cfg.tune_config.pruner = {"name": "MedianPruner", "n_warmup_steps": 3}

    study = _build_study(cfg.tune_config)
    sampler, pruner = study.sampler, study.pruner

    assert isinstance(sampler, optuna.samplers.TPESampler)
    assert isinstance(pruner, optuna.pruners.MedianPruner)

    assert sampler._n_startup_trials == 3
    assert pruner._n_warmup_steps == 3


def test_component_without_a_name_raises() -> None:
    cfg = _cfg()
    cfg.tune_config.pruner = {"n_warmup_steps": 3}  # no `name`

    with pytest.raises(ValueError, match="mapping with a `name` key"):
        _build_study(cfg.tune_config)


def test_max_epochs_caps_every_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DictConfig] = []
    monkeypatch.setattr(tune_module, "_fit", _stub_fit([0.5, 0.3], seen))

    cfg = _cfg(n_trials=2)
    cfg.tune_config.max_epochs = 4
    cfg.training_config.training.max_epochs = None  # resolved, as in a batch job
    _tune_run(cfg, argparse.Namespace())

    assert [trial_cfg.training_config.training.epochs for trial_cfg in seen] == [4, 4]
    assert [trial_cfg.training_config.training.max_epochs for trial_cfg in seen] == [4, 4]


def test_without_max_epochs_the_schedule_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[DictConfig] = []
    monkeypatch.setattr(tune_module, "_fit", _stub_fit([0.5], seen))

    _tune_run(_cfg(n_trials=1), argparse.Namespace())

    assert seen[0].training_config.training.get("epochs", None) is None


def test_objective_value_prefers_the_monitored_checkpoint() -> None:
    trainer = _trainer(
        [_checkpoint("val_metrics/other", 9.9), _checkpoint(MONITOR, 0.25)],
        {MONITOR: 0.9},
    )
    assert _objective_value(trainer, MONITOR) == 0.25


def test_objective_value_falls_back_to_callback_metrics() -> None:
    # a run with `save_top_k: 0` writes no monitored score, the last logged value is all there is
    trainer = _trainer([_checkpoint(MONITOR, None)], {MONITOR: 0.9})
    assert _objective_value(trainer, MONITOR) == 0.9


def test_objective_value_errors_when_the_monitor_was_never_logged() -> None:
    trainer = _trainer([], {"val_metrics/other": 0.9})

    with pytest.raises(RuntimeError, match="which the run never logged"):
        _objective_value(trainer, MONITOR)


def test_a_study_of_variants_alone_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuning only variants is the point of the feature, so it must not need a hyperparameter."""
    seen: list[DictConfig] = []
    monkeypatch.setattr(tune_module, "_fit", _stub_fit([0.5, 0.3], seen))

    cfg = _cfg(n_trials=2)
    del cfg.tune_config.hyperparameters
    cfg.tune_config.variants = {
        "depth": {
            "shallow": {"backbone_config.backbone.depth": 2},
            "deep": {"backbone_config.backbone.depth": 12},
        }
    }
    _tune_run(cfg, argparse.Namespace())

    assert len(seen) == 2
    assert all(trial_cfg.backbone_config.backbone.depth in (2, 12) for trial_cfg in seen)


def test_a_study_with_nothing_to_tune_raises() -> None:
    cfg = _cfg()
    del cfg.tune_config.hyperparameters

    with pytest.raises(ValueError, match="neither `hyperparameters` nor `variants`"):
        _tune_run(cfg, argparse.Namespace())
