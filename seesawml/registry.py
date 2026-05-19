"""SeeSawML public API.

`seesawml.registry` is the entry point for plugging downstream code into
SeeSawML. From it you register your own backbones, tasks, trackers,
processors, and commands so the SeeSawML CLI and config-driven builders pick
them up alongside the built-ins.

Setting up a plugin
-------------------

A plugin is just a Python module that calls SeeSawML's `register_*` functions
at import time. SeeSawML imports your plugin at CLI startup so the
registrations happen before any registry lookup. There are two ways to make
SeeSawML find it.

1. Entry point (recommended for any package you `pip` or `uv` install). In
   your project's `pyproject.toml`:

```toml
[project.entry-points."seesawml.plugins"]
mypkg = "mypkg.seesawml_plugin"
```

   The key (`mypkg`) is a label shown in `seesawml info`. The value points at
   the module to import. Importing the module is enough. SeeSawML does not
   call anything on it.

2. Environment variable (use for local code that is not packaged yet). Set
   `SEESAWML_PLUGINS` to a comma-separated list of importable module names:

```bash
export SEESAWML_PLUGINS=mypkg.seesawml_plugin,otherpkg.plugin
```

Both sources are read each time the CLI starts. If a plugin fails to import,
SeeSawML logs a warning and continues with the rest.

Registering things
------------------

Inside your plugin module, call the matching decorator from
`seesawml.registry`:

```python
from seesawml.commands import Command
from seesawml.models.backbone import Backbone
from seesawml.registry import (
    register_backbone,
    register_task,
    register_tracker,
    register_processor,
    register_command,
)


@register_backbone(name="MyBackbone")
class MyBackbone(Backbone):
    ...


def _my_run(cfg, args):
    print("running my-cmd")


register_command(Command(name="my-cmd", help="My custom command.", run=_my_run))
```

Each registered backbone, task, tracker, or processor becomes available by
name in the YAML config (`kind: MyBackbone`, etc.). Each registered command
becomes available as `seesawml my-cmd ...` on the CLI.

Naming rules per registry:

- backbones key on the class name, or the explicit `name=` kwarg.
- tasks key on the `name` class attribute.
- trackers key on the `kind` class attribute.
- processors key on the class name, or the explicit `name=` argument.
- commands key on the `Command.name` field.

Re-registering the same object under the same name is a no-op. Registering a
different object under an existing name raises `ValueError`.

Inspecting registries
---------------------

Read-only views of every registry are exposed on `seesawml.registry`:

```python
from seesawml.registry import BACKBONES, TASKS, TRACKERS, PROCESSORS, COMMANDS

print(sorted(BACKBONES))
```

The same information is printed by `seesawml info`, which also lists the
plugins that were loaded.

Library use
-----------

When using SeeSawML as a library (no CLI), call `load_plugins()` once before
looking anything up so the entry points and `$SEESAWML_PLUGINS` modules get
imported:

```python
from seesawml.registry import load_plugins

load_plugins()
```
"""

from importlib import import_module
from importlib.metadata import entry_points
from logging import getLogger
from os import environ
from types import MappingProxyType

from seesawml.commands import COMMAND_REGISTRY, register_command
from seesawml.models.backbone import BACKBONE_REGISTRY, register_backbone
from seesawml.models.tasks.base import TASK_REGISTRY, register_task
from seesawml.monitoring.trackers import TRACKER_REGISTRY, register_tracker
from seesawml.preprocessing.source_processors import PROCESSORS_REGISTRY, register_processor

BACKBONES = MappingProxyType(BACKBONE_REGISTRY)
TASKS = MappingProxyType(TASK_REGISTRY)
TRACKERS = MappingProxyType(TRACKER_REGISTRY)
PROCESSORS = MappingProxyType(PROCESSORS_REGISTRY)
COMMANDS = MappingProxyType(COMMAND_REGISTRY)

PLUGIN_ENTRY_POINT_GROUP = "seesawml.plugins"
PLUGIN_ENV_VAR = "SEESAWML_PLUGINS"

_log = getLogger(__name__)
_loaded = False
_loaded_plugin_names: list[str] = []


def load_plugins() -> None:
    """Import every registered plugin so their decorators fire.

    Discovers plugins from two sources, in order:

    1. Entry points under the `seesawml.plugins` group (PyPI-installed packages).
    2. Comma-separated module names in `$SEESAWML_PLUGINS`.
    """
    global _loaded
    if _loaded:
        return

    for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        try:
            ep.load()
        except Exception as e:
            _log.warning(f"failed to load plugin {ep.name!r} from entry point {ep.value!r}: {e}")
        else:
            _loaded_plugin_names.append(ep.name)

    raw = environ.get(PLUGIN_ENV_VAR, "").strip()
    if raw:
        for mod_name in (s.strip() for s in raw.split(",") if s.strip()):
            try:
                import_module(mod_name)
            except Exception as e:
                _log.warning(f"failed to import plugin module {mod_name!r} from ${PLUGIN_ENV_VAR}: {e}")
            else:
                _loaded_plugin_names.append(mod_name)

    _loaded = True


def loaded_plugin_names() -> list[str]:
    """Return the names of plugins that were successfully imported by `load_plugins`."""
    return list(_loaded_plugin_names)


__all__ = [
    "BACKBONES",
    "TASKS",
    "TRACKERS",
    "PROCESSORS",
    "COMMANDS",
    "register_backbone",
    "register_task",
    "register_tracker",
    "register_processor",
    "register_command",
    "load_plugins",
    "loaded_plugin_names",
    "PLUGIN_ENTRY_POINT_GROUP",
    "PLUGIN_ENV_VAR",
]
