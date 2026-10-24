import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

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


def register_command(
    cmd: Command | None = None,
    *,
    name: str | None = None,
    help: str = "",  # noqa: A002
    add_args: ArgsAdder | None = None,
    needs_config: bool = True,
) -> Any:
    """Add a `Command` to `COMMAND_REGISTRY`, keyed by `cmd.name`.

    Use as a decorator on the run function or imperatively:

    ```python
    @register_command(name="my-cmd", help="...")
    def my_cmd(cfg, args):
        ...

    my_cmd = register_command(Command(name="my-cmd", help="...", run=my_run))
    ```

    The decorator replaces the function with the registered `Command`. The
    name defaults to the function name.

    Re-registering the same `Command` instance is a no-op. Registering a
    different `Command` under an existing name raises `ValueError`.
    """
    if cmd is None:

        def _decorator(run: RunFn) -> Command:
            command = Command(
                name=name or run.__name__,
                help=help,
                add_args=add_args,
                run=run,
                needs_config=needs_config,
            )
            return register_command(command)

        return _decorator

    if not isinstance(cmd, Command):
        raise TypeError(f"register_command expected a Command, got {type(cmd).__name__}.")

    existing = COMMAND_REGISTRY.get(cmd.name)
    if existing is not None and existing is not cmd:
        raise ValueError(
            f"Command name {cmd.name!r} is already registered to a different Command, refusing to overwrite!"
        )

    COMMAND_REGISTRY[cmd.name] = cmd
    return cmd
