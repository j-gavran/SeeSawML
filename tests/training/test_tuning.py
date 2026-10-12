"""Unit tests for the optuna suggestion helpers behind `seesawml tune`."""

from typing import Any

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from seesawml.training.tuning import get_optuna_suggest, suggest_to_config


def _config(hyperparameters: dict[str, Any]) -> DictConfig:
    """A config shaped like the composed one: two groups plus the `tune_config` under test."""
    return OmegaConf.create(
        {
            "backbone_config": {
                "embedding_dim": 128,
                "backbone": {
                    "depth": 6,
                    "attention": {"embedding_dim": 128, "attn_dropout": 0.0},
                },
            },
            "training_config": {
                "training": {
                    "optimizer": {"optimizer_params": {"lr": 3.0e-4}},
                    "scheduler": {"scheduler_params": {"max_lr": 3.0e-4}},
                }
            },
            "tune_config": {"hyperparameters": hyperparameters},
        }
    )


def test_suggest_float_log() -> None:
    trial = optuna.trial.FixedTrial({"lr": 1.0e-3})
    assert get_optuna_suggest(trial, "lr", suggest="float", low=1.0e-5, high=1.0e-2, log=True) == 1.0e-3


def test_suggest_int_with_step() -> None:
    trial = optuna.trial.FixedTrial({"depth": 4})
    assert get_optuna_suggest(trial, "depth", suggest="int", low=2, high=8, step=2) == 4


def test_suggest_categorical() -> None:
    trial = optuna.trial.FixedTrial({"heads": 8})
    assert get_optuna_suggest(trial, "heads", suggest="categorical", choices=[4, 8, 16]) == 8


def test_categorical_without_choices_raises() -> None:
    trial = optuna.trial.FixedTrial({"heads": 8})
    with pytest.raises(ValueError, match="non-empty `choices`"):
        get_optuna_suggest(trial, "heads", suggest="categorical")


def test_unknown_suggest_raises() -> None:
    trial = optuna.trial.FixedTrial({"lr": 1.0e-3})
    # `loguniform` was a suggest type of optuna 3, it is `float` with `log: true` now
    with pytest.raises(ValueError, match="unknown `suggest: loguniform`"):
        get_optuna_suggest(trial, "lr", suggest="loguniform", low=1.0e-5, high=1.0e-2)


def test_missing_range_raises() -> None:
    trial = optuna.trial.FixedTrial({"lr": 1.0e-3})
    with pytest.raises(ValueError, match="needs both `low` and `high`"):
        get_optuna_suggest(trial, "lr", suggest="float", low=1.0e-5)


def test_log_with_step_raises() -> None:
    trial = optuna.trial.FixedTrial({"lr": 1.0e-3})
    with pytest.raises(ValueError, match="cannot be combined"):
        get_optuna_suggest(trial, "lr", suggest="float", low=1.0e-5, high=1.0e-2, log=True, step=0.1)


def test_one_value_reaches_every_target() -> None:
    """The YAML ties `lr` and `max_lr` with an anchor, so one sampled value must land on both."""
    config = _config(
        {
            "lr": {
                "suggest": "float",
                "low": 1.0e-5,
                "high": 1.0e-2,
                "log": True,
                "targets": [
                    "training_config.training.optimizer.optimizer_params.lr",
                    "training_config.training.scheduler.scheduler_params.max_lr",
                ],
            }
        }
    )

    suggest_to_config(config, optuna.trial.FixedTrial({"lr": 1.0e-3}))

    assert config.training_config.training.optimizer.optimizer_params.lr == 1.0e-3
    assert config.training_config.training.scheduler.scheduler_params.max_lr == 1.0e-3


def test_categorical_target_keeps_the_type() -> None:
    config = _config(
        {
            "embedding_dim": {
                "suggest": "categorical",
                "choices": [96, 128, 192],
                "targets": ["backbone_config.embedding_dim", "backbone_config.backbone.attention.embedding_dim"],
            }
        }
    )

    suggest_to_config(config, optuna.trial.FixedTrial({"embedding_dim": 192}))

    assert config.backbone_config.embedding_dim == 192
    assert config.backbone_config.backbone.attention.embedding_dim == 192


def test_unknown_target_raises() -> None:
    config = _config(
        {
            "attn_dropout": {
                "suggest": "float",
                "low": 0.0,
                "high": 0.2,
                "targets": ["backbone_config.backbone.attention.attn_droupout"],  # typo
            }
        }
    )

    with pytest.raises(ValueError, match="is not a key of the composed config"):
        suggest_to_config(config, optuna.trial.FixedTrial({"attn_dropout": 0.1}))


def test_missing_targets_raises() -> None:
    config = _config({"attn_dropout": {"suggest": "float", "low": 0.0, "high": 0.2}})

    with pytest.raises(ValueError, match="has no `targets`"):
        suggest_to_config(config, optuna.trial.FixedTrial({"attn_dropout": 0.1}))


def test_unknown_spec_key_raises() -> None:
    config = _config(
        {
            "attn_dropout": {
                "suggest": "float",
                "low": 0.0,
                "high": 0.2,
                "distribution": "uniform",  # not a key of the schema
                "targets": ["backbone_config.backbone.attention.attn_dropout"],
            }
        }
    )

    with pytest.raises(ValueError, match="unknown keys"):
        suggest_to_config(config, optuna.trial.FixedTrial({"attn_dropout": 0.1}))


def test_empty_hyperparameters_raises() -> None:
    config = _config({})

    with pytest.raises(ValueError, match="hyperparameters is empty"):
        suggest_to_config(config, optuna.trial.FixedTrial({}))
