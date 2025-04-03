import argparse
import os
from typing import Any

from f9columnar.utils.helpers import load_yaml
from omegaconf import DictConfig
from rich import print as rich_print

from seesaw.utils.hydra_initalize import get_hydra_config

INDENT_COLORS = ["red", "green", "blue", "yellow", "cyan"]


def get_help_config(config_entry: str, overrides: list[str] | None = None) -> DictConfig:
    help_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config/fakes")

    return get_hydra_config(
        config_path=help_config_path,
        config_name=config_entry,
        allow_absolute=True,
        overrides=overrides,
    )


def get_analysis_choices(config_name: str, config_entry: str = "training_config.yaml") -> dict[str, str]:
    config_path = os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], config_name, config_entry)

    config = load_yaml(config_path)

    choices = {}
    for d in config["defaults"]:
        if type(d) is dict:
            choices.update(d)

    return choices


def get_nested_value(dct: DictConfig | dict[str, Any], keys: str) -> Any:
    keys_list = keys.split(".")
    value = dct
    for key in keys_list:
        value = value[key]
    return value


def pretty_print_nested_dict(dct: dict[str, Any] | DictConfig, indent: int = 0) -> None:
    color = INDENT_COLORS[indent % len(INDENT_COLORS)]

    for key, value in dct.items():
        if key == "description":
            rich_print(" " * indent + f"[italic][white]{str(value)}")
            continue

        rich_print(" " * indent + f"[{color}]{str(key)}:")

        if isinstance(value, dict) or isinstance(value, DictConfig):
            pretty_print_nested_dict(value, indent + 1)
        else:
            rich_print(" " * (indent + 1) + f"[white]{str(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="Help for SeeSawML fakes.",
        description="Configuration helper, type help -p param1.param2.param3... to get the help for the parameter.",
    )

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        required=True,
        help="Main configuration directory.",
    )
    parser.add_argument(
        "-f",
        "--file",
        type=str,
        default="training_config",
        help="Config file entry point yaml file.",
    )
    parser.add_argument(
        "-p",
        "--parameter",
        type=str,
        required=True,
        help="Parameter name to get help for. Example: -p model_config.architecture_config.model.",
    )

    args = parser.parse_args()
    config_name, config_entry, param_name = args.config, args.file, args.parameter

    if not config_entry.endswith(".yaml"):
        config_entry = f"{config_entry}.yaml"

    choices = get_analysis_choices(config_name, config_entry)

    overrides = []
    for choice_k, choice_v in choices.items():
        if "override" not in choice_k:
            if choice_v is not None:
                overrides.append(f"{choice_k}={choice_v}")

    help_config = get_help_config(config_entry, overrides)

    help_field = get_nested_value(help_config, param_name)

    rich_print(f"[white]Help for {param_name}:")

    if type(help_field) is dict or type(help_field) is DictConfig:
        pretty_print_nested_dict(help_field, indent=1)
    else:
        rich_print(f" [italic]{help_field}")


if __name__ == "__main__":
    main()
