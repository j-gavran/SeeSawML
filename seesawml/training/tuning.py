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
        raise ValueError("tune_config.hyperparameters is empty.")

    with open_dict(config):
        for name, spec in hyperparameters.items():
            spec_dct = OmegaConf.to_container(spec, resolve=True)
            if not isinstance(spec_dct, dict):
                raise TypeError(f"Hyperparameter {name!r} must be a mapping, got {type(spec_dct).__name__}.")

            targets = spec_dct.pop("targets", None)
            if not targets:
                raise ValueError(f"Hyperparameter {name!r} has no `targets`.")

            unknown_keys = set(spec_dct) - SUGGEST_KEYS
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
