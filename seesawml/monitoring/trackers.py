from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

import torch
from torchmetrics import Metric

from seesawml.registry import TRACKER_REGISTRY, ensure_trackers_registered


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

    # `remove_priors: true` in the YAML, set by the builder: the tracker reads the scores of the classifier
    # corrected by the weight regression (`trackers_config.composition`), with the class yields removed
    remove_priors: bool = False

    # the kinds that can read the corrected scores
    supports_remove_priors: bool = False

    # `on_epoch_end: false` in the YAML, set by the builder: the tracker also runs in the validations that
    # `val_check_interval` adds within an epoch, by default it runs only in the one that ends the epoch
    on_epoch_end: bool = True

    # set by the tracker: it reads the classifier without the class weights of its loss, whose softmax is the
    # posterior of the event counts
    remove_class_weights: bool = False

    # when a tracker emits several scalars, the one named here keeps the bare
    # (monitorable) key `<stage>_metrics/<name>`, the rest get `_<metric>` suffixes
    primary_metric: str | None = None

    full_state_update: bool = False

    def __init__(self, name: str, plot: bool = False) -> None:
        # the list states hold every batch of the epoch, on the GPU a large validation set fills it
        super().__init__(compute_on_cpu=True)
        self.task_name = name
        self.plot_enabled = bool(plot)
        self._source_id_to_name: dict[int, str] | None = None

    def _move_list_states_to_cpu(self) -> None:
        """Move the chunks that the last `update` appended to the CPU.

        Replaces the torchmetrics version, which visits every chunk after every update and so grows with
        the square of the number of batches.
        """
        for key in self._defaults:
            chunks = getattr(self, key)
            if not isinstance(chunks, list):
                continue

            # the older chunks moved after their own update
            index = len(chunks) - 1
            while index >= 0 and chunks[index].device.type != "cpu":
                chunks[index] = chunks[index].cpu()
                index -= 1

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.task_name!r})"

    @property
    def corrected_suffix(self) -> str:
        """`_corrected` on the metrics and folders of a tracker with `remove_priors`."""
        return "_corrected" if self.remove_priors else ""

    def bind_source_names(self, mapping: dict[int, str | list[str]]) -> None:
        """Map source ids to display labels.

        Accepts source_id -> name or source_id -> [names]. Names sharing an id
        are joined into one label.
        """
        self._source_id_to_name = {
            sid: "_plus_".join(names) if isinstance(names, (list, tuple)) else names for sid, names in mapping.items()
        }

    def bind_model(self, model: Any) -> None:
        """Trainer hook: a handle to the backbone, for the trackers that read it."""
        return None

    def bind_modality_names(self, modality_id_to_name: dict[int, str]) -> None:
        """Trainer hook: the modality id -> name map, for the trackers that label by modality."""
        return None

    def bind_tasks(self, tasks: list[Any]) -> None:
        """Trainer hook: the tasks of the model, for the trackers that read a task head."""
        return None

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


class TrackerBuilder:
    """Build `TrackerTask` instances from a YAML config."""

    def __init__(self, config: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        ensure_trackers_registered()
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
            remove_priors = bool(cfg.pop("remove_priors", False))
            on_epoch_end = bool(cfg.pop("on_epoch_end", True))

            if kind is None:
                raise ValueError(f"Tracker {instance_name!r}: missing `kind`.")

            if kind not in self._registry:
                raise ValueError(
                    f"Tracker {instance_name!r}: unknown kind {kind!r} (registered: {sorted(self._registry)})."
                )

            tracker_cls = self._registry[kind]
            if remove_priors and not tracker_cls.supports_remove_priors:
                supported = []
                for name, cls in self._registry.items():
                    if cls.supports_remove_priors:
                        supported.append(name)

                raise ValueError(
                    f"Tracker {instance_name!r}: kind {kind!r} has no `remove_priors`, the kinds with it are "
                    f"{sorted(supported)}."
                )

            cfg.setdefault("name", instance_name)
            tracker = tracker_cls(**cfg)
            tracker.remove_priors = remove_priors
            tracker.on_epoch_end = on_epoch_end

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
