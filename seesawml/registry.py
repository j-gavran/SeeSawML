"""SeeSawML public API.

`seesawml.registry` is the entry point for plugging downstream code into
SeeSawML. From it you register your own backbones, tasks, trackers,
processors, and commands so the SeeSawML CLI and config-driven builders pick
them up alongside the built-ins.

!!! tip "Full example"
    A complete, runnable template that registers all five kinds and shows how to
    extend SeeSawML is in the [template repository](https://gitlab.cern.ch/ijs-f9-ljubljana/template-seesawml).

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
SeeSawML raises and aborts.

Registering things
------------------

Inside your plugin module, call the matching decorator from
`seesawml.registry`:

```python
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


@register_command(name="my-cmd", help="My custom command.")
def my_cmd(cfg, args):
    print("running my-cmd")
```

Each registered backbone, task, tracker, or processor becomes available by
name in the YAML config (`kind: MyBackbone`, etc.). Each registered command
becomes available as `seesawml my-cmd ...` on the CLI.

Naming rules per registry:

- backbones key on the class name, or the explicit `name=` kwarg.
- tasks key on the `name` class attribute.
- trackers key on the `kind` class attribute.
- processors key on the class name, or the explicit `name=` argument.
- commands key on the `Command.name` field, or the explicit `name=` kwarg of the
  decorator, or the function name.

Re-registering the same object under the same name is a no-op. Registering a
different object under an existing name raises `ValueError`.

Inspecting registries
---------------------

The registry tables are exposed on `seesawml.registry`:

The built-in backbones, tasks, trackers, and processors register themselves
lazily, so these tables are empty until something triggers their import. Call
`load_registered()` first to populate them. The CLI builders and `seesawml info`
do this for you, so a read after a build (or under `seesawml info`) already
reflects everything.

Library use
-----------

When using SeeSawML as a library (no CLI), call `load_registered()` once to
register the built-ins and `load_plugins()` once to import the entry-point and
`$SEESAWML_PLUGINS` modules, before looking anything up:

```python
from seesawml.registry import load_registered, load_plugins

load_registered()
load_plugins()
```

`load_registered()` pulls in torch and the data stack. The CLI calls it only for
commands that need a model (and for `seesawml info`), which is what keeps
`seesawml --help` and the data-only commands import-light.

The per-domain loaders populate a single registry by importing only that
domain's modules, leaving the other registries untouched:

```python
from seesawml.registry import ensure_processors_registered

ensure_processors_registered()  # fills PROCESSORS_REGISTRY only
```

`ensure_backbones_registered()`, `ensure_tasks_registered()`, and
`ensure_trackers_registered()` do the same for their registries.
`load_registered()` is all four together. They all pull in torch through the
analysis stack, so the saving is in skipping the other three domains, not in
avoiding torch.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from os import environ
from typing import TYPE_CHECKING

from seesawml.commands import COMMAND_REGISTRY, register_command

if TYPE_CHECKING:
    from f9columnar.pipeline.processors import Processor

    from seesawml.models.backbone import Backbone
    from seesawml.models.tasks.base import Task
    from seesawml.monitoring.trackers import TrackerTask


BACKBONE_REGISTRY: dict[str, type[Backbone]] = {}


def register_backbone(
    backbone_cls: type[Backbone] | None = None,
    name: str | None = None,
) -> type[Backbone]:
    """Add a `Backbone` subclass to `BACKBONE_REGISTRY`.

    Use as a class decorator (with or without an explicit name kwarg)
    or imperatively:

    ```python
    @register_backbone
    class MyBackbone(Backbone):
        ...

    @register_backbone(name="MyAlias")
    class MyBackbone(Backbone):
        ...

    register_backbone(MyBackbone)
    ```

    The registry key defaults to `backbone_cls.__name__`.
    """
    from seesawml.models.backbone import Backbone

    def _do_register(cls: type[Backbone]) -> type[Backbone]:
        if not isinstance(cls, type) or not issubclass(cls, Backbone):
            raise TypeError(f"register_backbone expected a Backbone subclass, got {cls!r}.")

        key = name or cls.__name__
        existing = BACKBONE_REGISTRY.get(key)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Backbone name {key!r} is already registered to {existing.__name__!r}; "
                f"refusing to overwrite with {cls.__name__!r}."
            )
        BACKBONE_REGISTRY[key] = cls
        return cls

    # bare `@register_backbone` (no parenthesis) - `backbone_cls` is the class
    if backbone_cls is not None:
        return _do_register(backbone_cls)

    # `@register_backbone(name=...)` - return the decorator
    return _do_register  # type: ignore[return-value]


TASK_REGISTRY: dict[str, type[Task]] = {}


def register_task(cls: type[Task]) -> type[Task]:
    """Decorator that adds a Task subclass to `TASK_REGISTRY`."""
    if not cls.name:
        raise ValueError(f"{cls.__name__}: must set `name` class attribute to register.")

    existing = TASK_REGISTRY.get(cls.name)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Task name {cls.name!r} already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {cls.__name__!r}."
        )
    TASK_REGISTRY[cls.name] = cls
    return cls


TRACKER_REGISTRY: dict[str, type[TrackerTask]] = {}


def register_tracker(cls: type[TrackerTask]) -> type[TrackerTask]:
    """Decorator that adds a TrackerTask subclass to `TRACKER_REGISTRY`."""
    if not cls.kind:
        raise ValueError(f"{cls.__name__}: must set `kind` class attribute to register.")

    existing = TRACKER_REGISTRY.get(cls.kind)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Tracker kind {cls.kind!r} already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {cls.__name__!r}."
        )

    TRACKER_REGISTRY[cls.kind] = cls
    return cls


PROCESSORS_REGISTRY: dict[str, type[Processor]] = {}


def register_processor(cls: type[Processor], name: str | None = None) -> type[Processor]:
    """Add a `Processor` subclass to the SeeSawML `PROCESSORS_REGISTRY`."""
    from f9columnar.pipeline.processors import Processor

    if not isinstance(cls, type) or not issubclass(cls, Processor):
        raise TypeError(f"register_processor expected a Processor subclass, got {cls!r}.")

    key = name or cls.__name__
    existing = PROCESSORS_REGISTRY.get(key)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"Processor name {key!r} is already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {cls.__name__!r}."
        )

    PROCESSORS_REGISTRY[key] = cls
    return cls


PLUGIN_ENTRY_POINT_GROUP = "seesawml.plugins"
PLUGIN_ENV_VAR = "SEESAWML_PLUGINS"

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
        return None

    for ep in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        try:
            ep.load()
        except Exception as e:
            raise RuntimeError(f"Failed to load plugin {ep.name!r} from entry point {ep.value!r}.") from e
        _loaded_plugin_names.append(ep.name)

    raw = environ.get(PLUGIN_ENV_VAR, "").strip()
    if raw:
        for mod_name in (s.strip() for s in raw.split(",") if s.strip()):
            try:
                import_module(mod_name)
            except Exception as e:
                raise RuntimeError(f"Failed to import plugin module {mod_name!r} from ${PLUGIN_ENV_VAR}.") from e
            _loaded_plugin_names.append(mod_name)

    _loaded = True


def loaded_plugin_names() -> list[str]:
    """Return the names of plugins that were successfully imported by `load_plugins`."""
    return list(_loaded_plugin_names)


# lazy built-in registration
_builtins_loaded = {
    "backbones": False,
    "tasks": False,
    "trackers": False,
    "processors": False,
}


def ensure_backbones_registered() -> None:
    """Import the built-in backbones so they populate `BACKBONE_REGISTRY`."""
    if _builtins_loaded["backbones"]:
        return None

    from seesawml.models import dnn  # noqa: F401
    from seesawml.models.attention.particle_attention import particle_transformer  # noqa: F401
    from seesawml.models.sets import deep_sets  # noqa: F401
    from seesawml.models.tokenized import tokenized_particle_transformer  # noqa: F401

    _builtins_loaded["backbones"] = True


def ensure_tasks_registered() -> None:
    """Import the built-in tasks so they populate `TASK_REGISTRY`."""
    if _builtins_loaded["tasks"]:
        return None

    from seesawml.models.tasks import (  # noqa: F401
        auxiliary,
        classification,
        hidden_objects,
        weight_regression,
    )

    _builtins_loaded["tasks"] = True


def ensure_trackers_registered() -> None:
    """Import the built-in trackers so they populate `TRACKER_REGISTRY`."""
    if _builtins_loaded["trackers"]:
        return None

    from seesawml.monitoring import tracker_tasks, weight_regression_trackers  # noqa: F401

    _builtins_loaded["trackers"] = True


def ensure_processors_registered() -> None:
    """Import the built-in processors so they populate `PROCESSORS_REGISTRY`."""
    if _builtins_loaded["processors"]:
        return None

    from seesawml.analysis import processors  # noqa: F401
    from seesawml.preprocessing import jet_features, source_processors  # noqa: F401

    _builtins_loaded["processors"] = True


def load_registered() -> None:
    """Register every built-in backbone, task, tracker, and processor."""
    ensure_backbones_registered()
    ensure_tasks_registered()
    ensure_trackers_registered()
    ensure_processors_registered()


__all__ = [
    "BACKBONE_REGISTRY",
    "COMMAND_REGISTRY",
    "PLUGIN_ENTRY_POINT_GROUP",
    "PLUGIN_ENV_VAR",
    "PROCESSORS_REGISTRY",
    "TASK_REGISTRY",
    "TRACKER_REGISTRY",
    "ensure_backbones_registered",
    "ensure_processors_registered",
    "ensure_tasks_registered",
    "ensure_trackers_registered",
    "load_plugins",
    "load_registered",
    "loaded_plugin_names",
    "register_backbone",
    "register_command",
    "register_processor",
    "register_task",
    "register_tracker",
]
