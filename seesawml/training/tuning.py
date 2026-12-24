from collections.abc import Iterable
from typing import Any

import optuna
from omegaconf import DictConfig, OmegaConf, open_dict

from seesawml.utils.logging import logger

SUGGEST_KEYS = {"suggest", "low", "high", "step", "log", "choices"}

# `OmegaConf.select` returns this when the key is absent, telling a missing key from a `null` one
_ABSENT = object()


def get_optuna_suggest(
    trial: optuna.trial.BaseTrial,
    name: str,
    suggest: str,
    low: float | int | None = None,
    high: float | int | None = None,
    step: float | int | None = None,
    log: bool = False,
    choices: list[Any] | None = None,
) -> Any:
    """Draw one value for `name` from `trial`.

    Parameters
    ----------
    trial : optuna.trial.BaseTrial
        The trial the value is drawn from. A `FixedTrial` replays a value instead of sampling one.
    name : str
        Name of the hyperparameter, the key optuna records the value under.
    suggest : str
        `int`, `float` or `categorical`. A log-uniform range is `float` with `log: true`.
    low : float | int | None
        Lower end of the range, included. Needed by `int` and `float`.
    high : float | int | None
        Upper end of the range, included. Needed by `int` and `float`.
    step : float | int | None
        Grid the range is sampled on, for example `0.05` for a dropout. `None` steps an `int` by 1
        and leaves a `float` continuous. Cannot be combined with `log`.
    log : bool
        Sample the range logarithmically, for a value whose interesting steps are factors rather
        than differences, such as a learning rate.
    choices : list[Any] | None
        The values a `categorical` is drawn from. Needed by `categorical`, ignored by the others.

    Returns
    -------
    Any
        The drawn value: an `int`, a `float`, or one element of `choices`.

    """
    if suggest == "categorical":
        if not choices:
            raise ValueError(
                f"Hyperparameter {name!r}: `suggest: categorical` needs a non-empty `choices` list, got {choices}."
            )

        return trial.suggest_categorical(name, list(choices))

    if suggest not in ("int", "float"):
        raise ValueError(
            f"Hyperparameter {name!r}: unknown `suggest: {suggest}`. It takes int, float or categorical. "
            "A log-uniform range is `suggest: float` with `log: true`."
        )

    if low is None or high is None:
        raise ValueError(
            f"Hyperparameter {name!r}: `suggest: {suggest}` needs both `low` and `high`, got low={low}, high={high}."
        )

    if log and step is not None:
        raise ValueError(
            f"Hyperparameter {name!r}: `log: true` and `step: {step}` cannot be combined. Drop one of the two."
        )

    if suggest == "int":
        if log:
            return trial.suggest_int(name, int(low), int(high), log=True)

        return trial.suggest_int(name, int(low), int(high), step=1 if step is None else int(step))

    if log:
        return trial.suggest_float(name, float(low), float(high), log=True)

    return trial.suggest_float(name, float(low), float(high), step=None if step is None else float(step))


def suggest_to_config(config: DictConfig, trial: optuna.trial.BaseTrial) -> DictConfig:
    """Sample every `tune_config.hyperparameters` entry of `config` into `config`, in place.

    One entry is sampled once and written to each of its `targets`, so values the
    YAML ties together with an anchor stay tied once the anchor is gone.

    Parameters
    ----------
    config : DictConfig
        The composed config of one trial, carrying the `tune_config` group. Its `targets` keys are
        overwritten, so pass the copy of this trial, not the config of the study.
    trial : optuna.trial.BaseTrial
        The trial the values are drawn from.

    Returns
    -------
    DictConfig
        The same `config` object, with every target of every entry overwritten.

    """
    hyperparameters = config.tune_config.get("hyperparameters", None)
    if not hyperparameters:
        return config

    with open_dict(config):
        for name, spec in hyperparameters.items():
            spec_dct = OmegaConf.to_container(spec, resolve=True)
            if not isinstance(spec_dct, dict):
                raise TypeError(f"Hyperparameter {name!r} must be a mapping, got {type(spec_dct).__name__}.")

            targets = spec_dct.pop("targets", None)
            if not targets:
                raise ValueError(f"Hyperparameter {name!r} has no `targets`.")

            unknown_keys = set(map(str, spec_dct)) - SUGGEST_KEYS
            if unknown_keys:
                raise ValueError(
                    f"Hyperparameter {name!r} has unknown keys {sorted(unknown_keys)}. "
                    f"It takes `targets` and {sorted(SUGGEST_KEYS)}."
                )

            if "suggest" not in spec_dct:
                raise ValueError(f"Hyperparameter {name!r} has no `suggest`. It takes int, float or categorical.")

            choices = spec_dct.get("choices", None)

            value = get_optuna_suggest(
                trial,
                str(name),
                suggest=str(spec_dct["suggest"]),
                low=spec_dct.get("low", None),
                high=spec_dct.get("high", None),
                step=spec_dct.get("step", None),
                log=bool(spec_dct.get("log", False)),
                choices=None if choices is None else list(choices),
            )

            for target in targets:
                if OmegaConf.select(config, str(target), default=_ABSENT) is _ABSENT:
                    raise ValueError(f"Hyperparameter {name!r}: target {target!r} is not a key of the composed config.")

                OmegaConf.update(config, str(target), value)

            logger.info(f"Trial {trial.number}: {name} = {value} -> {list(targets)}")

    return config


def variants_to_config(config: DictConfig, trial: optuna.trial.BaseTrial) -> DictConfig:
    """Sample every `tune_config.variants` entry of `config` into `config`, in place.

    A variant is one categorical whose choices are whole blocks of config keys, for settings that
    only mean anything together. It is applied before the hyperparameters, so a hyperparameter that
    writes to the same key wins.

    Parameters
    ----------
    config : DictConfig
        The composed config of one trial. Unlike a hyperparameter `target`, a variant writes keys
        the config does not have yet, since a block names the keys its choice needs.
    trial : optuna.trial.BaseTrial
        The trial the choices are drawn from.

    Returns
    -------
    DictConfig
        The same `config` object, with the keys of the chosen block written.

    """
    variants = config.tune_config.get("variants", None)
    if not variants:
        return config

    with open_dict(config):
        for name, choices in variants.items():
            block = OmegaConf.to_container(choices, resolve=True)
            if not isinstance(block, dict) or len(block) < 2:
                raise ValueError(
                    f"Variant {name!r} must be a mapping of two or more choice names, each holding the config "
                    f"keys that choice sets."
                )

            # sorted so the choices of a study keep their order when the YAML is reordered
            chosen = str(trial.suggest_categorical(str(name), sorted(map(str, block))))
            overrides = block[chosen]

            if not isinstance(overrides, dict) or not overrides:
                raise ValueError(
                    f"Variant {name!r}, choice {chosen!r} must be a non-empty mapping of dotted config keys to "
                    f"the values that choice sets."
                )

            for key, value in overrides.items():
                OmegaConf.update(config, str(key), value)

            logger.info(f"Trial {trial.number}: {name} = {chosen} -> {sorted(overrides)}")

    return config


def _reject_tune_config_keys(what: str, keys: Iterable[Any]) -> None:
    """Refuse config keys of the `tune_config` group itself, which a trial cannot change."""
    offenders = sorted(str(key) for key in keys if str(key).startswith("tune_config."))
    if offenders:
        raise ValueError(f"{what} writes {offenders}, which the study reads before the first trial.")


def validate_tune_config(tune_conf: DictConfig) -> None:
    """Check the blocks of `tune_config` once, before the study spends a trial on a mistake."""
    hyperparameters = tune_conf.get("hyperparameters", None) or {}
    variants = tune_conf.get("variants", None) or {}

    if not hyperparameters and not variants:
        raise ValueError("tune_config has neither `hyperparameters` nor `variants`, so there is nothing to tune.")

    shared = sorted(set(hyperparameters) & set(variants))
    if shared:
        raise ValueError(f"tune_config: {shared} name both a hyperparameter and a variant, rename one of the two.")

    for name, spec in hyperparameters.items():
        _reject_tune_config_keys(f"Hyperparameter {name!r}", spec.get("targets", None) or [])

    for name, choices in variants.items():
        for choice, block in choices.items():
            _reject_tune_config_keys(f"Variant {name!r}, choice {choice!r}", block or [])
