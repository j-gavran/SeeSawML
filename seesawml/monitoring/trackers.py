from __future__ import annotations

from abc import abstractmethod
from typing import Any, Mapping

import torch
from torchmetrics import Metric


class TrackerTask(Metric):
    """Base class for one metric / one plot.

    Lifecycle per stage (train/val/test):
        `reset() -> update(...) -> compute() -> plot(save_dir)`

    Subclasses declare any extra accumulator state in `__init__` via
    `self.add_state(name, default, dist_reduce_fx=...)`. Plot data that
    should reflect the global (gathered) view is computed inside `compute()`
    and cached into a plain instance attribute (`self._plot_cache`).
    """

    # registry key - overridden by subclasses
    kind: str = ""

    # multi-task trainings set this per-tracker so each tracker reads the correct head
    bound_task: str | None = None

    full_state_update: bool = False

    def __init__(self, name: str, plot: bool = False) -> None:
        super().__init__()
        self.task_name = name
        self.plot_enabled = bool(plot)
        self._source_id_to_name: dict[int, str] | None = None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.task_name!r})"

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        """Map source ids to display labels.

        Accepts source_id -> name or source_id -> [names]. Names sharing an id
        are joined into one label.
        """
        self._source_id_to_name = {
            sid: "_plus_".join(names) if isinstance(names, (list, tuple)) else names for sid, names in mapping.items()
        }

    def _key_for(self, source_id: int) -> str:
        if self._source_id_to_name and source_id in self._source_id_to_name:
            return self._source_id_to_name[source_id]
        return f"source_{source_id}"

    @abstractmethod
    def update(self, logits: torch.Tensor, view: Any) -> None:
        """Accumulate one batch of predictions into the metric state."""

    @abstractmethod
    def compute(self) -> dict[str, torch.Tensor]:
        """Return scalar metrics keyed by short name (e.g. `{"auroc": tensor}`)."""
        pass

    def plot(self, save_dir: str, postfix: str = "") -> None:
        """Render any plots associated with this tracker.

        The trainer only invokes this on rank 0 under DDP. Plot data must
        come from `self._plot_cache` (populated inside compute) if it
        should reflect the global gathered state.
        """
        return None

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        """Extra dirs (siblings of `save_dir`) this tracker also wrote into.

        Override when `plot()` writes to folders outside its own `save_dir`
        so the trainer can pick those files up for artifact logging.
        """
        return []


TRACKER_REGISTRY: dict[str, type[TrackerTask]] = {}


def register_tracker(tracker_cls: type[TrackerTask]) -> type[TrackerTask]:
    """Decorator that adds a TrackerTask subclass to `TRACKER_REGISTRY`."""
    if not tracker_cls.kind:
        raise ValueError(f"{tracker_cls.__name__}: must set `kind` class attribute to register.")

    existing = TRACKER_REGISTRY.get(tracker_cls.kind)
    if existing is not None and existing is not tracker_cls:
        raise ValueError(
            f"Tracker kind {tracker_cls.kind!r} already registered to {existing.__name__!r}; "
            f"refusing to overwrite with {tracker_cls.__name__!r}."
        )

    TRACKER_REGISTRY[tracker_cls.kind] = tracker_cls
    return tracker_cls


class TrackerBuilder:
    """Build `TrackerTask` instances from a YAML config."""

    def __init__(self, config: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self._config: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (config or {}).items()}
        self._registry: dict[str, type[TrackerTask]] = dict(TRACKER_REGISTRY)

    @property
    def registry(self) -> dict[str, type[TrackerTask]]:
        return dict(self._registry)

    def add_tracker(self, tracker_cls: type[TrackerTask]) -> TrackerBuilder:
        if not tracker_cls.kind:
            raise ValueError(f"{tracker_cls.__name__}: must set `kind` to add to a builder.")
        self._registry[tracker_cls.kind] = tracker_cls

        return self

    def add_trackers(self, *tracker_classes: type[TrackerTask]) -> TrackerBuilder:
        for tracker_cls in tracker_classes:
            self.add_tracker(tracker_cls)

        return self

    def build(self) -> list[TrackerTask]:
        out: list[TrackerTask] = []
        for instance_name, raw in self._config.items():
            cfg = dict(raw)
            kind = cfg.pop("kind", None)
            bound_task = cfg.pop("task", None)

            if kind is None:
                raise ValueError(f"Tracker {instance_name!r}: missing `kind`.")

            if kind not in self._registry:
                raise ValueError(
                    f"Tracker {instance_name!r}: unknown kind {kind!r} (registered: {sorted(self._registry)})."
                )

            cfg.setdefault("name", instance_name)
            tracker = self._registry[kind](**cfg)

            if bound_task is not None:
                tracker.bound_task = str(bound_task)

            out.append(tracker)

        return out


def build_trackers(
    config: Mapping[str, Mapping[str, Any]] | None,
    extra_trackers: list[type[TrackerTask]] | None = None,
) -> list[TrackerTask]:
    """Convenience wrapper: build trackers from a config block."""
    builder = TrackerBuilder(config)

    if extra_trackers:
        builder.add_trackers(*extra_trackers)

    return builder.build()
