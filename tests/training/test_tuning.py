"""Unit tests for the optuna suggestion helpers behind `seesawml tune`."""

from typing import Any

import optuna
import pytest
from omegaconf import DictConfig, OmegaConf

from seesawml.training.tuning import (
    get_optuna_suggest,
    suggest_to_config,
    validate_tune_config,
    variants_to_config,
)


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


def test_no_hyperparameters_is_a_no_op() -> None:
    """A study may tune variants alone, so an absent block is not an error here."""
    config = _config({})

    assert suggest_to_config(config, optuna.trial.FixedTrial({})) is config


def _variant_config(variants: dict[str, Any]) -> DictConfig:
    config = _config({"lr": {"suggest": "float", "low": 1.0e-5, "high": 1.0e-2, "targets": ["x"]}})
    config.tune_config.variants = variants
    return config


def test_variant_writes_every_key_of_the_chosen_block() -> None:
    config = _variant_config(
        {
            "pooling": {
                "cross": {"backbone_config.backbone.pooling.kind": "cross"},
                "global_token": {
                    "backbone_config.backbone.pooling.kind": "class",
                    "backbone_config.backbone.pooling.group": "cls",  # a key the config does not have
                    "backbone_config.backbone.attention.attn_dropout": 0.0,
                },
            }
        }
    )

    variants_to_config(config, optuna.trial.FixedTrial({"pooling": "global_token"}))

    assert config.backbone_config.backbone.pooling.kind == "class"
    assert config.backbone_config.backbone.pooling.group == "cls"


def test_variant_leaves_the_blocks_not_chosen_alone() -> None:
    config = _variant_config(
        {
            "pooling": {
                "cross": {"backbone_config.backbone.pooling.kind": "cross", "backbone_config.embedding_dim": 64},
                "global_token": {"backbone_config.backbone.pooling.kind": "class"},
            }
        }
    )

    variants_to_config(config, optuna.trial.FixedTrial({"pooling": "global_token"}))

    assert config.backbone_config.backbone.pooling.kind == "class"
    assert config.backbone_config.embedding_dim == 128  # the key of the other block is untouched


def test_variant_can_unset_a_key_with_null() -> None:
    """The pooling parser reads a `null` key as absent, which is how a block drops one."""
    config = _variant_config(
        {
            "pooling": {
                "cross": {"backbone_config.backbone.depth": 6},
                "shallow": {"backbone_config.backbone.depth": None},
            }
        }
    )

    variants_to_config(config, optuna.trial.FixedTrial({"pooling": "shallow"}))

    assert config.backbone_config.backbone.depth is None


def test_variant_with_one_choice_raises() -> None:
    config = _variant_config({"pooling": {"cross": {"backbone_config.backbone.pooling.kind": "cross"}}})

    with pytest.raises(ValueError, match="two or more choice names"):
        variants_to_config(config, optuna.trial.FixedTrial({"pooling": "cross"}))


def test_variant_choice_must_be_a_mapping() -> None:
    config = _variant_config({"pooling": {"cross": "kind=cross", "global_token": {"a.b": 1}}})

    with pytest.raises(ValueError, match="non-empty mapping of dotted config keys"):
        variants_to_config(config, optuna.trial.FixedTrial({"pooling": "cross"}))


def test_no_variants_block_is_a_no_op() -> None:
    config = _config({"lr": {"suggest": "float", "low": 1.0e-5, "high": 1.0e-2, "targets": ["x"]}})

    assert variants_to_config(config, optuna.trial.FixedTrial({})) is config


def test_validate_accepts_variants_alone() -> None:
    """The point of a variant is to be tunable on its own, with no hyperparameter."""
    config = _config({})
    config.tune_config.variants = {"pooling": {"a": {"backbone_config.backbone.depth": 4}, "b": {"x": 1}}}

    validate_tune_config(config.tune_config)


def test_validate_rejects_a_study_with_neither_block() -> None:
    config = _config({})

    with pytest.raises(ValueError, match="neither `hyperparameters` nor `variants`"):
        validate_tune_config(config.tune_config)


def test_validate_rejects_a_name_used_by_both() -> None:
    """Optuna records one value per name, and the collision error it raises names neither entry."""
    config = _config({"depth": {"suggest": "int", "low": 4, "high": 8, "targets": ["backbone_config.backbone.depth"]}})
    config.tune_config.variants = {"depth": {"a": {"backbone_config.backbone.depth": 4}, "b": {"x": 1}}}

    with pytest.raises(ValueError, match="name both a hyperparameter and a variant"):
        validate_tune_config(config.tune_config)


def test_validate_rejects_a_target_in_the_tune_config() -> None:
    config = _config({"budget": {"suggest": "int", "low": 1, "high": 9, "targets": ["tune_config.max_epochs"]}})

    with pytest.raises(ValueError, match="before the first trial"):
        validate_tune_config(config.tune_config)


def test_validate_rejects_a_variant_key_in_the_tune_config() -> None:
    config = _config({})
    config.tune_config.variants = {"budget": {"short": {"tune_config.max_epochs": 5}, "long": {"x": 1}}}

    with pytest.raises(ValueError, match="before the first trial"):
        validate_tune_config(config.tune_config)
