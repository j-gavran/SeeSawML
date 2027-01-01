from dataclasses import dataclass
from typing import Any, cast

import lightning as L
import torch
from f9columnar.ml.sources import SourcesConfigBuilder
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import LRSchedulerTypeUnion, OptimizerLRScheduler
from omegaconf import DictConfig, OmegaConf
from torch import nn

from seesawml.models.autoregressive.generation.codebook import add_codebook
from seesawml.models.embeddings.composer import ComposerAux
from seesawml.models.model_builder import build_backbone
from seesawml.models.tasks.base import Task, TasksBuilder, WeightedLossBuffer
from seesawml.monitoring.diagnostics import EventMean, log_model_str, log_rel_gen_gap
from seesawml.monitoring.tracker_runner import TrackerRunner, build_composition
from seesawml.monitoring.trackers import TrackerBuilder, TrackerTask
from seesawml.training.batch import LoaderBatch, ModelInputs, SourceBatchView, source_views
from seesawml.training.class_weights import add_class_weights
from seesawml.training.finetune import FinetuneSchedule
from seesawml.training.lr_schedulers import build_lr_scheduler
from seesawml.training.mc_weights import add_mc_weight_yields, add_weight_bins
from seesawml.training.optimizers import build_optimizer
from seesawml.training.probe_gradients import clip_grad_norms, find_probe_params, grad_norms
from seesawml.training.source_weights import add_source_weights
from seesawml.training.z_per_class import add_z_per_class


@dataclass(slots=True)
class StepLosses:
    """Hold the losses of one step, and the logits they come from.

    Attributes
    ----------
    loss : torch.Tensor
        The mean loss over the sources, weighted by their events and by the source weights. A scalar.
    task_losses : dict[str, torch.Tensor]
        The same mean for every task, detached and keyed by `task.name`.
    source_logits : list[dict[str, torch.Tensor]]
        The detached logits of every source, keyed by `task.name`. Empty in training, which does not need them.
    """

    loss: torch.Tensor
    task_losses: dict[str, torch.Tensor]
    source_logits: list[dict[str, torch.Tensor]]


class UnifiedLightningModule(L.LightningModule):
    """Train, validate and test one backbone with several tasks on the batches of several sources.

    A step gets one batch per source. In training, the backbone can run the events of all sources in one pass, see
    `Backbone.forward_sources`. Every task gives a loss from its own head. The loss of a source is the sum of its
    task losses, each times the weight of its task. The loss of the step is the mean over the sources, weighted by
    their events and by the source weights.

    Validation and test also log the metrics of the tasks and hand the logits to the trackers, which are logged
    and plotted at the end of the evaluation. The optimizer and the scheduler come from the `training` block of
    the model config. Use `build_unified_module` to build the module from the configs.

    Parameters
    ----------
    model_conf : DictConfig
        The model config: the backbone, the embedders and the `training` block with the optimizer, the scheduler,
        the source weights and the finetune schedule. `tracker_composition` holds `trackers_config.composition`.
    sources_conf : dict[str, Any]
        The dataset config with the sources.
    tasks : list[Task]
        The tasks of the model, at least one. Every task brings its head and its loss.
    dataset_conf : DictConfig
        The dataset config, which the backbone builder reads.
    run_name : str | None
        Name of the run, a subdirectory of `plot_dir`.
    trackers : list[TrackerTask] | None
        The trackers that run in validation and test.
    plot_dir : str | None
        Directory for the plots of the trackers. `None` plots nothing.
    composer_aux : ComposerAux | None
        The composer state of a checkpoint. With it the composer is rebuilt from the checkpoint, and the files
        of the sources (scalers, bins) are not read again.
    check_metrics_n_epoch : int | None
        The trackers run in the validation of every N-th epoch. `None` never runs them in validation.
    plot_metrics_n_epoch : int | None
        The trackers plot in the validation of every N-th epoch, if they run in it. `None` never plots.

    Attributes
    ----------
    model : nn.Module
        The backbone from `build_backbone`, with the head of every task.
    tasks : list[Task]
        The tasks, registered on the module as an `nn.ModuleList`.
    trackers : list[TrackerTask]
        The trackers, registered on the module as an `nn.ModuleList`.
    tracker_runner : TrackerRunner
        Hands the logits to the trackers, and logs and plots them.
    source_loss : WeightedLossBuffer | None
        The weight of every source in the loss of a step. `None` without `training.source_weights`.
    source_name_to_index : dict[str, int]
        The index of every source name, from the backbone.

    Raises
    ------
    ValueError
        If there is no task, an N-epoch argument is below 1, or a tracker sets `remove_priors` without a
        composition for its task.
    """

    def __init__(
        self,
        model_conf: DictConfig,
        sources_conf: dict[str, Any],
        tasks: list[Task],
        dataset_conf: DictConfig,
        run_name: str | None = None,
        trackers: list[TrackerTask] | None = None,
        plot_dir: str | None = None,
        composer_aux: ComposerAux | None = None,
        check_metrics_n_epoch: int | None = 1,
        plot_metrics_n_epoch: int | None = 1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["tasks", "trackers", "composer_aux"])

        self.model_conf = model_conf
        self.training_conf = model_conf.training

        self.check_metrics_n_epoch = None if check_metrics_n_epoch is None else int(check_metrics_n_epoch)
        self.plot_metrics_n_epoch = None if plot_metrics_n_epoch is None else int(plot_metrics_n_epoch)
        for n_epoch in (self.check_metrics_n_epoch, self.plot_metrics_n_epoch):
            if n_epoch is not None and n_epoch < 1:
                raise ValueError(f"check_metrics_n_epoch and plot_metrics_n_epoch must be null or >= 1, got {n_epoch}.")

        # an `nn.ModuleList` iterates as plain `nn.Module`s, the casts keep the type of its entries
        self.tasks = cast(list[Task], nn.ModuleList(tasks))

        self.source_loss: WeightedLossBuffer | None = None
        source_weights = self.training_conf.get("source_weights", None)
        if source_weights is not None:
            self.source_loss = WeightedLossBuffer(source_weights)

        sources = SourcesConfigBuilder.from_config(sources_conf).build()
        backbone, self._composer_aux = build_backbone(model_conf, sources, tasks, dataset_conf, composer_aux)
        self.model: nn.Module = backbone
        self.source_name_to_index = backbone.source_name_to_index

        # one compiled call for all sources, only in training: in evaluation the sources end at different steps
        self._train_losses = self._losses
        if backbone.compile_kwargs is not None:
            self._train_losses = torch.compile(self._losses, **backbone.compile_kwargs)

        # per-block learning-rate scales of a finetune run
        self._finetune_schedule: FinetuneSchedule | None = None
        finetune_cfg = self.training_conf.get("finetune", None)
        if finetune_cfg is not None:
            self._finetune_schedule = FinetuneSchedule.from_yaml(finetune_cfg, self.model)

        # the head parameters of the tasks with `detach_features`, their gradients are logged and clipped apart
        self._probe_param_ids = find_probe_params(self.model, tasks)

        # the trackers stay registered here, the runner hands them the logits and logs them
        self.trackers = cast(list[TrackerTask], nn.ModuleList(trackers or []))
        eval_tasks = self._stage_tasks("val")
        self.tracker_runner = TrackerRunner(
            self.trackers,
            eval_tasks,
            composition=build_composition(eval_tasks, model_conf.get("tracker_composition", None)),
            plot_dir=plot_dir,
            run_name=run_name,
        )
        self.tracker_runner.bind_model(self.model)

        # the means of the current epoch by stage and name, see `_log_mean`
        self._means: dict[str, dict[str, EventMean]] = {"train": {}, "val": {}, "test": {}}

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # persist disk-loaded composer aux so any user can rebuild it
        checkpoint["composer_aux"] = self._composer_aux

    def forward(self, batch: ModelInputs) -> dict[str, torch.Tensor]:
        """Return `per_task_logits` keyed by `task.name`."""
        # the next call of a compiled model may use the memory of its outputs again
        return {name: value.clone() for name, value in self.model(batch).items()}

    def _stage_tasks(self, stage: str) -> list[Task]:
        """Return the tasks of a stage. Validation and test leave out those with `train_only`."""
        return [task for task in self.tasks if stage == "train" or not task.train_only]

    def _log_mean(self, stage: str, name: str, value: torch.Tensor, n_events: int, prog_bar: bool = False) -> None:
        """Log a value of `n_events` events, for its mean over all events of the epoch."""
        means = self._means[stage]
        if name not in means:
            means[name] = EventMean().to(value.device)

            # once is enough, Lightning reads the mean at the end of the epoch
            key = f"{stage}_metrics/{name}"
            self.log(key, means[name], on_step=False, on_epoch=True, prog_bar=prog_bar, metric_attribute=key)

        means[name].update(value, n_events)

    def _losses(self, views: list[SourceBatchView], stage: str) -> StepLosses:
        """Run the model on the batch of every source.

        A task with `learnable_weight` uses the uncertainty weighting, its loss becomes
        `exp(-s) * loss + 0.5 * s`, where `s = log(sigma^2)` is a learnable scalar of the task.

        Parameters
        ----------
        views : list[SourceBatchView]
            The batch of every source, see `source_views`.
        stage : str
            The stage of the step: `train`, `val` or `test`.

        Returns
        -------
        StepLosses
            The losses of the step and the logits of every source.
        """
        losses: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        tasks = self._stage_tasks(stage)
        task_losses: dict[str, list[torch.Tensor]] = {task.name: [] for task in tasks}
        source_logits: list[dict[str, torch.Tensor]] = []

        if stage == "train":
            outputs = self.model.forward_sources(views)  # type: ignore[operator]
        else:
            outputs = [self.forward(view.inputs) for view in views]

        for view, logits in zip(views, outputs, strict=True):
            weight = view.y.new_full((), view.y.shape[0], dtype=torch.float32)
            if self.source_loss is not None:
                weight = weight * self.source_loss.weights[view.source_index]

            terms: list[torch.Tensor] = []
            for task in tasks:
                term = task.loss(logits[task.name], view, stage=stage)
                task_losses[task.name].append(term.detach() * weight)

                if task.log_sigma_sq is not None:
                    term = torch.exp(-task.log_sigma_sq) * term + 0.5 * task.log_sigma_sq

                terms.append(task.loss_lambda * term)

            losses.append(torch.stack(terms).sum() * weight)
            weights.append(weight)
            if stage != "train":
                source_logits.append({name: value.detach() for name, value in logits.items()})

        # without the minimum, a step whose sources all have the weight zero would give NaN
        total_weight = torch.stack(weights).sum().clamp_min(1.0e-7)

        return StepLosses(
            loss=torch.stack(losses).sum() / total_weight,
            task_losses={name: torch.stack(values).sum() / total_weight for name, values in task_losses.items()},
            source_logits=source_logits,
        )

    def _shared_step(self, views: list[SourceBatchView], stage: str, track: bool = False) -> torch.Tensor:
        """Run the model on the batch of every source, log the losses and the metrics, and return the loss.

        Parameters
        ----------
        views : list[SourceBatchView]
            The batch of every source, see `source_views`.
        stage : str
            The stage of the step: `train`, `val` or `test`.
        track : bool
            Whether the trackers read the logits.

        Returns
        -------
        torch.Tensor
            The loss of the step, see `_losses`. A scalar.
        """
        compute = self._train_losses if stage == "train" else self._losses
        step = compute(views, stage)
        tasks = self._stage_tasks(stage)

        if stage != "train":
            for view, logits in zip(views, step.source_logits, strict=True):
                for task in tasks:
                    for name, value in task.metrics(logits[task.name], view).items():
                        self._log_mean(stage, name, value, view.y.shape[0])

                if track:
                    self.tracker_runner.update(logits, view)

        n_events = sum(view.y.shape[0] for view in views)

        self._log_mean(stage, "loss", step.loss, n_events, prog_bar=stage != "test")
        for task in tasks:
            self._log_mean(stage, f"total_{task.name}_loss", step.task_losses[task.name], n_events)

            if task.log_sigma_sq is not None and stage == "train":
                s = task.log_sigma_sq.detach()
                self._log_mean(stage, f"{task.name}_log_sigma_sq", s, n_events)
                self._log_mean(stage, f"{task.name}_effective_weight", torch.exp(-s), n_events)

        return step.loss

    def training_step(self, batch: LoaderBatch, batch_idx: int) -> torch.Tensor:
        return self._shared_step(source_views(batch, self.source_name_to_index), "train")

    def validation_step(self, batch: LoaderBatch, batch_idx: int) -> None:
        views = source_views(batch, self.source_name_to_index)
        self._shared_step(views, "val", track=self._every_n_epoch(self.check_metrics_n_epoch))

    def test_step(self, batch: LoaderBatch, batch_idx: int) -> None:
        self._shared_step(source_views(batch, self.source_name_to_index), "test", track=True)

    def on_train_start(self) -> None:
        log_model_str(self)

    def on_train_epoch_start(self) -> None:
        self._means["train"] = {}

    def on_validation_start(self) -> None:
        self._means["val"] = {}

        trainer = self.trainer
        if trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking or trainer.should_stop:
            epoch_end = True
        else:
            epoch_end = trainer.fit_loop.epoch_loop._num_ready_batches_reached()

        self.tracker_runner.start(epoch_end)

    def on_validation_epoch_end(self) -> None:
        if self._every_n_epoch(self.check_metrics_n_epoch):
            # plots only come on the epochs that also run the trackers
            self.tracker_runner.flush(self, "val", plot=self._every_n_epoch(self.plot_metrics_n_epoch))

        train, val = self._means["train"], self._means["val"]
        if not train or not val:
            return None

        # validation runs without the tasks that are only trained, so the gap leaves out their part of the train loss
        train_loss = train["loss"].compute()
        for task in self.tasks:
            if task.train_only:
                train_loss = train_loss - task.loss_lambda * train[f"total_{task.name}_loss"].compute()

        log_rel_gen_gap(self, train_loss, val["loss"].compute())

    def on_test_start(self) -> None:
        log_model_str(self)

    def on_test_epoch_start(self) -> None:
        self._means["test"] = {}
        self.tracker_runner.start()

    def on_test_epoch_end(self) -> None:
        self.tracker_runner.flush(self, "test")

    def _every_n_epoch(self, n_epoch: int | None) -> bool:
        """Return whether the current epoch, counted from 1, is a multiple of `n_epoch`. `None` is never."""
        return n_epoch is not None and (self.current_epoch + 1) % n_epoch == 0

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if not self.trainer._logger_connector.should_update_logs:
            return None

        for name, norm in grad_norms(self.parameters(), self._probe_param_ids, self.device).items():
            self.log(f"train_metrics/{name}", norm, on_step=True, on_epoch=False)

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Clip each stop-gradient probe head as its own group (norm algorithm only)."""
        if gradient_clip_val is not None and gradient_clip_val <= 0:
            return None

        by_norm = (gradient_clip_algorithm or "norm").lower() == "norm"
        if gradient_clip_val is not None and by_norm and self._probe_param_ids:
            clip_grad_norms(self.parameters(), self._probe_param_ids, gradient_clip_val)
        else:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )

    def configure_optimizers(self) -> OptimizerLRScheduler:
        finetune = self._finetune_schedule
        scheduler_cfg = self.training_conf.get("scheduler", None)
        if finetune is not None and (scheduler_cfg is None or scheduler_cfg.get("interval", "step") != "step"):
            raise ValueError("training.finetune needs `training.scheduler` with `interval: step`.")

        prefix_of = None if finetune is None else finetune.prefix_of
        optimizer = build_optimizer(self, self.training_conf.optimizer, prefix_of=prefix_of)
        if scheduler_cfg is None:
            return {"optimizer": optimizer}

        scheduler, interval = build_lr_scheduler(optimizer, scheduler_cfg)
        if finetune is not None:
            finetune.scale_learning_rates(scheduler, step=0)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": scheduler_cfg.get("monitor", "val_metrics/loss"),
                "interval": interval,
            },
        }

    def lr_scheduler_step(self, scheduler: LRSchedulerTypeUnion, metric: Any | None) -> None:
        if self._finetune_schedule is None:
            super().lr_scheduler_step(scheduler, metric)
            return None

        # a recursive torch scheduler reads the current lr, so hand it the unscaled one back first
        for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = base_lr

        super().lr_scheduler_step(scheduler, metric)
        self._finetune_schedule.scale_learning_rates(scheduler, self.trainer.global_step)


def build_unified_module(
    model_conf: DictConfig,
    sources_conf: dict[str, Any],
    dataset_conf: DictConfig,
    run_name: str | None = None,
    plot_dir: str | None = None,
    composer_aux: ComposerAux | None = None,
    check_metrics_n_epoch: int | None = 1,
    plot_metrics_n_epoch: int | None = 1,
) -> UnifiedLightningModule:
    """Build a (general, multi-task) `UnifiedLightningModule` from configs.

    When `composer_aux` is supplied (e.g. by `load_checkpoint`) the composer
    is rebuilt from its captured state instead of re-reading per-source
    pickles, allowing any user to load a checkpoint without access
    to the training host's auxiliary files.
    """
    # config modifications that must be done before the tasks are built
    add_class_weights(model_conf, dataset_conf)
    add_source_weights(model_conf, dataset_conf)
    add_mc_weight_yields(model_conf, dataset_conf)
    add_z_per_class(model_conf, dataset_conf)
    add_weight_bins(model_conf, dataset_conf)
    add_codebook(model_conf, dataset_conf)

    # what a task falls back to when its own block does not set it
    shared: dict[str, Any] = {}

    loss = model_conf.training.get("loss", None)
    if loss is not None:
        shared["loss"] = loss

    classes = model_conf.get("classes", None)
    if classes is not None:
        shared["classes"] = OmegaConf.to_container(classes, resolve=True)

    # the tasks read the same momentum fields as the particle attention
    momentum_unit = OmegaConf.select(model_conf, "backbone.particle_attention.momentum_unit")
    if momentum_unit is not None:
        shared["momentum_unit"] = str(momentum_unit)

    trackers_cfg = model_conf.get("trackers", None)
    if trackers_cfg is not None:
        trackers_cfg = OmegaConf.to_container(trackers_cfg, resolve=True)

    return UnifiedLightningModule(
        model_conf=model_conf,
        sources_conf=sources_conf,
        tasks=TasksBuilder.from_model_conf(model_conf).build(**shared),
        dataset_conf=dataset_conf,
        run_name=run_name,
        trackers=TrackerBuilder(trackers_cfg).build() if trackers_cfg else None,
        plot_dir=plot_dir,
        composer_aux=composer_aux,
        check_metrics_n_epoch=check_metrics_n_epoch,
        plot_metrics_n_epoch=plot_metrics_n_epoch,
    )
