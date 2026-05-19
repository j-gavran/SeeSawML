import argparse
import logging
import os
import sys
from functools import cache
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import MissingConfigException
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from seesawml.commands import COMMAND_REGISTRY, Command, register_command
from seesawml.models.backbone import BACKBONE_REGISTRY
from seesawml.models.tasks.base import TASK_REGISTRY
from seesawml.monitoring.trackers import TRACKER_REGISTRY
from seesawml.preprocessing.source_processors import PROCESSORS_REGISTRY
from seesawml.registry import load_plugins, loaded_plugin_names
from seesawml.utils.loggers import LOGGING_LEVEL, setup_logger


@cache
def _command_entry_points() -> dict[str, EntryPoint]:
    """Discover every command entry point declared under `seesawml.commands`."""
    return {ep.name: ep for ep in entry_points(group="seesawml.commands")}


def list_commands() -> list[str]:
    """Return the sorted names of all registered commands.

    Unions the runtime `COMMAND_REGISTRY` (populated by `register_command`,
    including built-ins and plugin commands) with the `seesawml.commands`
    entry-point group.
    """
    return sorted(set(COMMAND_REGISTRY) | set(_command_entry_points()))


def get_command(name: str) -> Command:
    """Resolve the `Command` backing the named command.

    Checks the runtime `COMMAND_REGISTRY` first (no import cost). Falls back
    to the `seesawml.commands` entry-point group, importing the target module.
    """
    if name in COMMAND_REGISTRY:
        return COMMAND_REGISTRY[name]

    eps = _command_entry_points()
    if name not in eps:
        raise KeyError(f"unknown command {name!r}; registered: {list_commands()}")

    obj = eps[name].load()
    if not isinstance(obj, Command):
        raise TypeError(f"entry point {name!r} resolved to {type(obj).__name__}. Expected `seesawml.commands.Command`.")

    return obj


def load_config(config_dir: str | Path, config_name: str, overrides: list[str] | None = None) -> DictConfig:
    """Compose a Hydra config tree from disk.

    Resolves the `defaults:` chain rooted at `<config_dir>/<config_name>.yaml`
    and applies any CLI `overrides` on top, returning the fully-merged config.
    Clears the global Hydra singleton first so the call is safe to repeat
    within a single process (e.g. from tests or notebooks).

    Parameters
    ----------
    config_dir : str or pathlib.Path
        Directory containing the entry-point YAML. Resolved to an absolute
        path before being handed to Hydra.
    config_name : str
        File stem of the entry-point YAML, without the `.yaml` extension.
    overrides : list of str, optional
        Hydra-style `key=value` overrides applied after composition
        (e.g. `["model_config.training.max_epochs=10"]`). Defaults to
        `None`, treated as an empty list.

    Returns
    -------
    omegaconf.DictConfig
        The fully-resolved Hydra config tree.

    """
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    config_dir_abs = str(Path(config_dir).resolve())

    with initialize_config_dir(config_dir=config_dir_abs, version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides or [])

    return cfg


def _info_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    plugins = loaded_plugin_names()

    logging.info(
        "\n[bold][red]Populated registries:[/bold][/red]\n"
        "  backbones      (%3d): %s\n"
        "  tasks          (%3d): %s\n"
        "  trackers       (%3d): %s\n"
        "  processors     (%3d): %s\n"
        "  commands       (%3d): %s\n"
        "  plugins        (%3d): %s",
        len(BACKBONE_REGISTRY),
        sorted(BACKBONE_REGISTRY),
        len(TASK_REGISTRY),
        sorted(TASK_REGISTRY),
        len(TRACKER_REGISTRY),
        sorted(TRACKER_REGISTRY),
        len(PROCESSORS_REGISTRY),
        sorted(PROCESSORS_REGISTRY),
        len(list_commands()),
        list_commands(),
        len(plugins),
        sorted(plugins),
    )


info = register_command(
    Command(
        name="info",
        help="Dump the populated registries.",
        run=_info_run,
    )
)


def _yaml_config_add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--save-path",
        type=Path,
        required=True,
        help="Destination YAML file to write the fully-resolved Hydra config to.",
    )


def _yaml_config_run(cfg: DictConfig, args: argparse.Namespace) -> None:
    save_path: Path = args.save_path
    if save_path.is_dir():
        save_path = save_path / "config.yaml"

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(OmegaConf.to_yaml(cfg, resolve=True))
    logging.info(f"Wrote resolved config to {save_path}")


yaml_config = register_command(
    Command(
        name="yaml-config",
        help="Save the joined, fully-resolved Hydra config to a YAML file.",
        add_args=_yaml_config_add_args,
        run=_yaml_config_run,
    )
)


def _print_top_level_help() -> None:
    console = Console()

    console.print(
        Panel.fit(
            Text("seesawml", style="bold cyan") + Text(" - SeeSawML command line interface", style="white"),
            border_style="cyan",
        )
    )

    console.print(
        Text.assemble(
            ("Usage: ", "bold"),
            ("seesawml ", "cyan"),
            ("[global flags] ", "yellow"),
            ("<command> ", "magenta"),
            ("[command flags] ", "yellow"),
            ("[overrides ...]", "green"),
        )
    )
    console.print()

    flags = Table(show_header=False, box=None, padding=(0, 2), title_style="bold")
    flags.title = "[bold]Global flags[/bold]"
    flags.title_justify = "left"
    flags.add_column(style="yellow", no_wrap=True)
    flags.add_column(style="dim")
    flags.add_row("--config-dir DIR", "directory holding the entry-point YAML\n(falls back to $ANALYSIS_ML_CONFIG_DIR)")
    flags.add_row("--config-name NAME", "entry-point YAML stem (default: config)")
    flags.add_row("--log-level LEVEL", "debug/info/warning/error (default: info)")
    console.print(flags)
    console.print()

    console.print(
        Text.assemble(
            ("Available commands: ", "bold"),
            (", ".join(list_commands()), "magenta"),
        )
    )
    console.print()

    console.print("[bold]Overrides[/bold]")
    console.print(
        Text.assemble(
            ("  Positional Hydra-style ", ""),
            ("key=value", "green"),
            (" parameters that modify the final config:\n", ""),
            ("    +key=value", "green"),
            (" - add a missing key\n", ""),
            ("    key=value ", "green"),
            (" - override an existing key\n", ""),
            ("    ~key      ", "green"),
            (" - remove a key", ""),
        )
    )
    console.print()

    console.print(
        Text.assemble(
            ("Run ", "dim"),
            ("seesawml <command> --help", "cyan"),
            (" for per-command flags.", "dim"),
        )
    )


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    # pass 1: top-level flags + command name (no plugin imports yet)
    pre = argparse.ArgumentParser(prog="seesawml", add_help=False)
    pre.add_argument(
        "--config-dir",
        default=None,
    )
    pre.add_argument(
        "--config-name",
        default="config",
    )
    pre.add_argument(
        "--log-level",
        default="info",
    )
    pre_args, rest = pre.parse_known_args(argv)

    # shown when -h/--help is the first non-global-flag token,  or when no command was given
    if not rest:
        _print_top_level_help()
        return 0

    if rest[0] in ("-h", "--help"):
        _print_top_level_help()
        return 0

    cmd_name, cmd_argv = rest[0], rest[1:]

    # configure logging before importing plugins
    setup_logger(pre_args.log_level)

    # discover downstream plugins so their `register_*` decorators fire
    # before any registry lookup happens
    load_plugins()

    # pass 2: lazily resolve only the requested command and build its subparser
    try:
        cmd = get_command(cmd_name)
    except KeyError:
        err = Console(stderr=True)
        err.print(
            Text.assemble(
                ("seesawml: ", "bold red"),
                ("unknown command ", ""),
                (repr(cmd_name), "yellow"),
                (".", ""),
            )
        )
        err.print(
            Text.assemble(
                ("registered: ", "dim"),
                (", ".join(list_commands()), "magenta"),
            )
        )
        err.print(
            Text.assemble(
                ("Add new ones via ", "dim"),
                ("register_command(...)", "cyan"),
                (" from ", "dim"),
                ("seesawml.registry", "cyan"),
                (", or the ", "dim"),
                ("seesawml.commands", "cyan"),
                (" entry-point group in ", "dim"),
                ("pyproject.toml", "cyan"),
                (".", "dim"),
            )
        )
        return 2

    cmd_parser = argparse.ArgumentParser(
        prog=f"seesawml {cmd.name}",
        description=cmd.help,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if cmd.add_args is not None:
        cmd.add_args(cmd_parser)

    cmd_parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra-style key=value overrides applied after composition.",
    )
    cmd_args = cmd_parser.parse_args(cmd_argv)

    config_dir = pre_args.config_dir or os.environ.get("ANALYSIS_ML_CONFIG_DIR", None)
    if not config_dir:
        cmd_parser.error(
            "--config-dir is required when ANALYSIS_ML_CONFIG_DIR is not set. "
            "Run the SeeSawML setup script or pass --config-dir explicitly."
        )

    try:
        cfg = load_config(config_dir, pre_args.config_name, overrides=cmd_args.overrides)
    except MissingConfigException:
        config_dir_abs = Path(config_dir).resolve()
        available = sorted(p.stem for p in config_dir_abs.glob("*.yaml") if p.is_file())
        err = Console(stderr=True)
        err.print(
            Text.assemble(
                ("seesawml: ", "bold red"),
                ("could not find entry-point config ", ""),
                (repr(pre_args.config_name), "yellow"),
                (" in ", ""),
                (str(config_dir_abs), "cyan"),
                (".", ""),
            )
        )
        if available:
            err.print(
                Text.assemble(
                    ("available: ", "dim"),
                    (", ".join(available), "magenta"),
                )
            )
            err.print(
                Text.assemble(
                    ("Pass ", "dim"),
                    ("--config-name <name>", "cyan"),
                    (" to pick one.", "dim"),
                )
            )
        else:
            err.print(Text("no *.yaml files found at the top level of the config dir.", style="dim"))
        return 2

    yaml_level = cfg.get("min_logging_level", None) if isinstance(cfg, DictConfig) else None
    if yaml_level and yaml_level.lower() != pre_args.log_level.lower():
        logging.getLogger().setLevel(LOGGING_LEVEL[yaml_level.lower()])

    cmd.run(cfg, cmd_args)

    return 0


if __name__ == "__main__":
    sys.exit(main())
