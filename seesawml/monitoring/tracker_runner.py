import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import lightning as L
import torch
from torch import nn

from seesawml.models.tasks.base import Task
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.monitoring.trackers import TrackerTask
from seesawml.utils.logging import logger


def build_composition(
    tasks: Sequence[Task], composition: Mapping[str, Any] | None
) -> dict[str, WeightRegressionManager]:
    """Build the manager that composes a classifier with its weight head, from `trackers_config.composition`.

    Parameters
    ----------
    tasks : Sequence[Task]
        The tasks of the model.
    composition : Mapping[str, Any] | None
        The `trackers_config.composition` block with the keys `task`, `weight_task` and `composition_eps`.
        `None` without the block.

    Returns
    -------
    dict[str, WeightRegressionManager]
        The manager by the name of its classifier task. Empty without the block.

    Raises
    ------
    ValueError
        If the block has an unknown key or no `weight_task`.
    """
    if composition is None:
        return {}

    unknown = sorted(set(composition) - {"task", "weight_task", "composition_eps"})
    if unknown:
        raise ValueError(f"trackers_config.composition has unknown keys {unknown}.")

    if "weight_task" not in composition:
        raise ValueError("trackers_config.composition needs `weight_task`, the weight head to compose with.")

    classifier_task = str(composition.get("task", "classification"))
    manager = WeightRegressionManager(
        tasks,
        classifier_task,
        str(composition["weight_task"]),
        float(composition.get("composition_eps", 1.0e-4)),
    )

    return {classifier_task: manager}


def _comet_artifact_name(d: str, path: str, limit: int = 100) -> str:
    """Return the name of a plot in comet, which rejects names longer than 100 characters.

    Parameters
    ----------
    d : str
        Directory of the plot.
    path : str
        Path of the plot file.
    limit : int
        Longest name that comet takes.

    Returns
    -------
    str
        `<directory>/<file>`. A name over the limit loses its `_step_<n>` part, then the end of its stem.
    """
    name = f"{os.path.basename(d)}/{os.path.basename(path)}"
    if len(name) <= limit:
        return name

    name = re.sub(r"_step_\d+", "", name)
    if len(name) <= limit:
        return name

    stem, ext = os.path.splitext(name)
    return stem[: limit - len(ext)] + ext


def _upload_plots(experiment_logger: Any, tracker: TrackerTask, save_dir: str, postfix: str) -> None:
    """Upload the plots that a tracker just wrote to the mlflow or comet experiment.

    Parameters
    ----------
    experiment_logger : Any
        The logger of the Lightning module. Nothing is uploaded without an `experiment`.
    tracker : TrackerTask
        The tracker that wrote the plots.
    save_dir : str
        Directory of the plots of the tracker.
    postfix : str
        The stage, epoch and step in the file names. Only the files with it are uploaded.
    """
    experiment = getattr(experiment_logger, "experiment", None)
    run_id = getattr(experiment_logger, "run_id", None)
    if experiment is None:
        return None

    for d in [save_dir, *tracker.extra_save_dirs(save_dir)]:
        if not os.path.isdir(d):
            continue

        files = [os.path.join(d, f) for f in os.listdir(d) if postfix in f and f.endswith((".png", ".pdf"))]
        if not files:
            continue

        artifact_path = f"plots/{os.path.basename(d)}"
        for path in files:
            try:
                # MLflow: experiment.log_artifact(run_id, local_path, artifact_path)
                if run_id is not None and hasattr(experiment, "log_artifact"):
                    try:
                        experiment.log_artifact(run_id, path, artifact_path)
                        continue
                    except TypeError:
                        experiment.log_artifact(path, artifact_path)
                        continue

                # Comet: experiment.log_image(local_path, name=...)
                if hasattr(experiment, "log_image"):
                    experiment.log_image(path, name=_comet_artifact_name(d, path))
                    continue

            except Exception as exc:  # noqa: BLE001 - a failed plot upload must not stop the training
                logger.warning(f"Tracker {tracker.task_name!r}: failed to upload {path} ({exc})")


class TrackerRunner:
    """Run the trackers of an evaluation: hand them the logits of every batch, then log and plot them.

    The trackers stay registered on the Lightning module, which moves them to its device. A tracker reads the logits
    of its task, the first task without a `task`. With `remove_priors` it reads the classifier composed with the
    weight head, which needs the `composition` of its task.

    Parameters
    ----------
    trackers : list[TrackerTask]
        The trackers to run.
    tasks : list[Task]
        The tasks of the model, whose logits the trackers read.
    composition : dict[str, WeightRegressionManager] | None
        The managers of `build_composition`, by classifier task.
    plot_dir : str | None
        Directory for the plots. `None` plots nothing.
    run_name : str | None
        Name of the run, a subdirectory of `plot_dir`.

    Raises
    ------
    ValueError
        If a tracker sets `remove_priors` and its task has no composition.
    """

    def __init__(
        self,
        trackers: list[TrackerTask],
        tasks: list[Task],
        composition: dict[str, WeightRegressionManager] | None = None,
        plot_dir: str | None = None,
        run_name: str | None = None,
    ) -> None:
        self.trackers = trackers
        self.tasks = tasks
        self.composition = composition or {}
        self.plot_dir = plot_dir
        self.run_name = run_name

        # set by `start`: an evaluation within a training epoch runs only the trackers with `on_epoch_end: false`
        self.epoch_end = True

        # only the trackers with `remove_priors` read the scores corrected by the weight head
        for tracker in self.trackers:
            if not getattr(tracker, "remove_priors", False):
                continue

            task_name = self.task_name_of(tracker)
            if task_name not in self.composition:
                raise ValueError(
                    f"Tracker {tracker.task_name!r} sets `remove_priors`, which needs a `trackers_config.composition` "
                    f"block for its task {task_name!r}."
                )

            logger.info(
                f"Tracker {tracker.task_name!r} reads the scores of {task_name!r} corrected by the weight head."
            )

    def bind_model(self, model: nn.Module) -> None:
        """Give the trackers the backbone, the tasks and the names of the sources and modalities.

        Parameters
        ----------
        model : nn.Module
            The backbone that the trackers read the names from.
        """
        composer = getattr(model, "composer", None)
        modality_registry: dict[str, int] = (
            dict(composer.modality_registry) if composer is not None and hasattr(composer, "modality_registry") else {}
        )
        modality_id_to_name: dict[int, str] = {idx: name for name, idx in modality_registry.items()}

        # per-name index -> source name
        source_index_to_name = {idx: name for name, idx in getattr(model, "source_name_to_index", {}).items()}

        for tracker in self.trackers:
            tracker.bind_model(model)
            tracker.bind_tasks(self.tasks)
            tracker.bind_source_names(source_index_to_name)
            tracker.bind_modality_names(modality_id_to_name)

    def task_name_of(self, tracker: Any) -> str:
        """Return the name of the task whose logits a tracker reads.

        Parameters
        ----------
        tracker : Any
            The tracker, with its task in `bound_task`.

        Returns
        -------
        str
            The `bound_task` of the tracker, or the first task without one.

        Raises
        ------
        ValueError
            If the model has no task with that name.
        """
        bound = getattr(tracker, "bound_task", None)
        if bound is None:
            return self.tasks[0].name

        if bound not in {t.name for t in self.tasks}:
            raise ValueError(
                f"Tracker {tracker.task_name!r}: bound_task {bound!r} not in registered "
                f"tasks {[t.name for t in self.tasks]}."
            )

        return bound

    def start(self, epoch_end: bool = True) -> None:
        """Reset the trackers for a new evaluation.

        Parameters
        ----------
        epoch_end : bool
            Whether the evaluation ends a training epoch. Within an epoch only the trackers with
            `on_epoch_end: false` run.
        """
        self.epoch_end = epoch_end
        for tracker in self.trackers:
            tracker.reset()

    def _active_trackers(self) -> list[TrackerTask]:
        """Return the trackers of this evaluation.

        Returns
        -------
        list[TrackerTask]
            All trackers at the end of an epoch, else those with `on_epoch_end: false`.
        """
        active: list[TrackerTask] = []
        for tracker in self.trackers:
            if self.epoch_end or not tracker.on_epoch_end:
                active.append(tracker)

        return active

    def update(self, logits: dict[str, torch.Tensor], view: Any) -> None:
        """Hand the logits of one source batch to the trackers of this evaluation.

        Parameters
        ----------
        logits : dict[str, torch.Tensor]
            The logits of every task of the model.
        view : Any
            The `SourceBatchView` of the batch.
        """
        # the composed logits `(B, K)` of each classifier, their softmax is the physical posterior
        composed: dict[str, torch.Tensor] = {}

        for tracker in self._active_trackers():
            task_name = self.task_name_of(tracker)
            if getattr(tracker, "remove_priors", False):
                if task_name not in composed:
                    manager = self.composition[task_name]
                    if manager.log_class_weight.device != logits[task_name].device:
                        manager.to(logits[task_name].device)

                    composed[task_name] = manager(logits, view.source_name_indices.long().view(-1)).detach()

                task_logits = composed[task_name]
                # a `Binary*` tracker reads one logit, the log-odds of class 1 against class 0
                if str(getattr(tracker, "kind", "")).startswith("Binary"):
                    task_logits = task_logits[:, 1:] - task_logits[:, :1]

                tracker.update(task_logits, view)
                continue

            task_logits = self._convert_binary_logits(tracker, task_name, logits[task_name])
            if getattr(tracker, "remove_class_weights", False):
                task_logits = self._remove_class_weights(task_name, task_logits, view)

            tracker.update(task_logits, view)

    def _remove_class_weights(self, task_name: str, task_logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Return the classifier logits without the class weights of its loss.

        Parameters
        ----------
        task_name : str
            Name of the classifier task.
        task_logits : torch.Tensor
            The logits of the classifier, `(B, K)`.
        view : Any
            The `SourceBatchView` of the batch.

        Returns
        -------
        torch.Tensor
            The logits minus the log class weights, `(B, K)`. Their softmax is the posterior of the event counts.
            A class with weight zero gets `-inf`. A classifier without class weights keeps its logits.
        """
        classifier = WeightRegressionManager.find_task(self.tasks, task_name)

        # `class_weights: auto` gives a weight per source and class, a manual dict one per class
        per_source = getattr(classifier, "per_source_class_weight", None)
        manual = getattr(classifier, "manual_class_weight", None)
        if per_source is not None:
            class_weight = per_source[view.source_name_indices.long().view(-1)]
        elif manual is not None:
            class_weight = manual.to(task_logits.device).expand_as(task_logits)
        else:
            return task_logits

        # `class_weights: auto` gives 0 to a class a source has no events of, it has no posterior there
        return torch.where(class_weight > 0.0, task_logits - torch.log(class_weight), float("-inf"))

    def _convert_binary_logits(self, tracker: Any, task_name: str, task_logits: torch.Tensor) -> torch.Tensor:
        """Return one-column logits of a two-class task in the two-column form that a multiclass tracker reads.

        Parameters
        ----------
        tracker : Any
            The tracker that reads the logits. A `Binary*` tracker keeps the one column.
        task_name : str
            Name of the task of the logits.
        task_logits : torch.Tensor
            The logits of the task, `(B, 1)` for a binary head.

        Returns
        -------
        torch.Tensor
            `[0, x]` of shape `(B, 2)` for the one logit `x` of a two-class task, else the logits as they are.
        """
        # keep logits that do not have the one column shape
        if task_logits.dim() != 2 or task_logits.shape[-1] != 1:
            return task_logits

        # keep the one logit for the `Binary*` trackers
        if str(getattr(tracker, "kind", "")).startswith("Binary"):
            return task_logits

        # convert the logits only for a classification task that has two classes
        for task in self.tasks:
            if task.name == task_name and getattr(task, "n_classes", None) == 2:
                # the form `[0, x]` is equal to the binary multiclass form:
                # `softmax([0, x]) == [1 - sigmoid(x), sigmoid(x)]`
                return torch.cat([torch.zeros_like(task_logits), task_logits], dim=-1)

        return task_logits

    def flush(self, module: L.LightningModule, stage: str, plot: bool = True) -> None:
        """Log the metrics of the trackers of this evaluation, plot them and reset every tracker.

        The metrics are computed and logged on every rank, the plots are drawn on rank zero only.

        Parameters
        ----------
        module : L.LightningModule
            The module that logs the metrics. Its epoch and step go into the plot names, its logger gets the plots.
        stage : str
            The stage of the evaluation, `val` or `test`.
        plot : bool
            Whether the trackers with `plot: true` draw their plots.
        """
        if not self.trackers:
            return None

        is_rank_zero = bool(getattr(module.trainer, "is_global_zero", True))

        # phase 1 (all ranks, in lockstep)
        for tracker in self._active_trackers():
            metrics = tracker.compute()

            primary = getattr(tracker, "primary_metric", None)
            for metric_name, value in metrics.items():
                if metric_name == primary:
                    key = f"{stage}_metrics/{tracker.task_name}"
                else:
                    # `_corrected` for a tracker with `remove_priors`, so a copy without it does not collide
                    key = f"{stage}_metrics/{metric_name}{tracker.corrected_suffix}"

                module.log(key, value, on_epoch=True, sync_dist=True)

        # phase 2 (rank 0 only)
        if plot and is_rank_zero and self.plot_dir is not None:
            plot_base = os.path.join(self.plot_dir, self.run_name) if self.run_name else self.plot_dir
            for tracker in self._active_trackers():
                if tracker.plot_enabled:
                    save_dir = os.path.join(plot_base, tracker.task_name)
                    os.makedirs(save_dir, exist_ok=True)

                    postfix = f"{stage}_epoch_{module.current_epoch}_step_{module.global_step}"
                    tracker.plot(save_dir, postfix=postfix)

                    _upload_plots(module.logger, tracker, save_dir, postfix)

        # reset on every rank so tracker state stays symmetric across ranks and epochs
        for tracker in self.trackers:
            tracker.reset()
