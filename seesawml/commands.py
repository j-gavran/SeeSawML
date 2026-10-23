import argparse
from collections.abc import Callable
from dataclasses import dataclass, field

from omegaconf import DictConfig

ArgsAdder = Callable[[argparse.ArgumentParser], None]
RunFn = Callable[[DictConfig, argparse.Namespace], None]


@dataclass
class Command:
    """A CLI command with argparse spec and runner.

    Parameters
    ----------
    name : str
        Display name of the command (typically matches the entry-point key).
    help : str
        Short description shown in `seesawml <name> --help`.
    add_args : ArgsAdder | None
        Callback invoked with the per-command `argparse.ArgumentParser` so the
        command can register its own flags. `None` means no extra flags.
    run : RunFn
        Runner called with the resolved Hydra `cfg` and the parsed
        `argparse.Namespace` carrying both the per-command flags and the
        Hydra `overrides` positional list.
    needs_config : bool
        Whether the command reads the YAML config.
    """

    name: str
    help: str = ""
    add_args: ArgsAdder | None = None
    run: RunFn = field(default=lambda cfg, args: None)
    needs_config: bool = True


COMMAND_REGISTRY: dict[str, Command] = {}


def register_command(cmd: Command) -> Command:
    """Add a `Command` instance to `COMMAND_REGISTRY`, keyed by `cmd.name`.

    ```python
    my_cmd = register_command(Command(name="my-cmd", help="...", run=my_run))
    ```

    Re-registering the same `Command` instance is a no-op. Registering a
    different `Command` under an existing name raises `ValueError`.
    """
    if not isinstance(cmd, Command):
        raise TypeError(f"register_command expected a Command, got {type(cmd).__name__}.")

    existing = COMMAND_REGISTRY.get(cmd.name)
    if existing is not None and existing is not cmd:
        raise ValueError(
            f"Command name {cmd.name!r} is already registered to a different Command, refusing to overwrite!"
        )

    COMMAND_REGISTRY[cmd.name] = cmd
    return cmd
