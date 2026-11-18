from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import lightning as L
import torch
from f9columnar.ml.sources import SourcesConfig, SourcesConfigBuilder
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import LRSchedulerTypeUnion, OptimizerLRScheduler
from omegaconf import DictConfig, OmegaConf
from torch import nn

from seesawml.models.embeddings.composer import ComposerAux
from seesawml.models.model_builder import build_backbone
from seesawml.models.tasks.base import Task, TasksBuilder, WeightedLossBuffer
from seesawml.monitoring.diagnostics import (
    RunningLoss,
    log_field_embedder_alphas,
    log_model_str,
    log_moe_block_metrics,
    log_rel_gen_gap,
)
from seesawml.monitoring.tracker_runner import TrackerRunner, build_composition
from seesawml.monitoring.trackers import TrackerTask, build_trackers
from seesawml.training.batch import SourceBatchView, iter_combined_batch, unpack_source_batch
from seesawml.training.class_weights import add_class_weights
from seesawml.training.finetune import FinetuneSchedule
from seesawml.training.lr_schedulers import build_lr_scheduler
from seesawml.training.mc_weights import add_mc_weight_yields
from seesawml.training.optimizers import build_optimizer
from seesawml.training.probe_gradients import clip_grad_norms, find_probe_params, grad_norms
from seesawml.training.source_weights import add_source_weights
from seesawml.training.z_per_class import add_weight_head_statistics


@dataclass(slots=True)
class StepOutput:
    """Hold the loss of one step over all its sources, and what the logging reads of each source.

    Attributes
    ----------
    loss : torch.Tensor
        Mean loss over the sources, weighted by their events and their source weights. A scalar.
    batch_sizes : list[int]
        Number of events of every source.
    raw_losses : list[dict[str, torch.Tensor]]
        For every source, the unweighted loss of each task by its name.
    views : list[SourceBatchView]
        The batch of every source. Kept in validation and test only, for the task metrics and the trackers.
    logits : list[dict[str, torch.Tensor]]
        For every source, the logits of each task by its name. Kept in validation and test only.
    """

    loss: torch.Tensor
    batch_sizes: list[int]
    raw_losses: list[dict[str, torch.Tensor]]
    views: list[SourceBatchView]
    logits: list[dict[str, torch.Tensor]]

    @property
    def n_events(self) -> int:
        """Return the number of events of the step, over all its sources."""
        return sum(self.batch_sizes)


class UnifiedLightningModule(L.LightningModule):
    """Train, validate and test one backbone with several tasks on the batches of several sources.

    A step gets one batch per source (see `iter_combined_batch`) and runs the model once per source. Every task
    gives a loss from its own head. The loss of a source is the sum of its task losses, each times the weight of
    its task. The loss of the step is the mean over the sources, weighted by their events and by the source
    weights.

    Validation and test also log the metrics of the tasks and hand the logits to the trackers, which are logged
    and plotted at the end of the evaluation. The optimizer and the scheduler come from the `training` block of
    the model config. Use `build_unified_module` to build the module from the configs.

    Parameters
    ----------
    model_conf : DictConfig
        The model config: the backbone, the embedders and the `training` block with the optimizer, the scheduler,
        the source weights and the finetune schedule. `tracker_composition` holds `trackers_config.composition`.
    sources_conf : SourcesConfig | DictConfig | dict[str, Any]
        The sources of the dataset, as their config or already built.
    tasks : Task | list[Task]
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
    tasks : nn.ModuleList
        The tasks, registered so that their parameters train and move with the module.
    trackers : list[TrackerTask]
        The trackers, registered on the module as an `nn.ModuleList`.
    tracker_runner : TrackerRunner
        Hands the logits to the trackers, and logs and plots them.
    source_loss : WeightedLossBuffer | None
        The weight of every source in the loss of a step. `None` without `training.source_weights`.
    source_id_to_names : dict[int, list[str]]
        The names of the sources that share each source id.

    Raises
    ------
    ValueError
        If there is no task, `training.source_weights` is still a string such as `auto`, an N-epoch argument is
        below 1, or a tracker sets `remove_priors` without a composition for its task.
    """

    def __init__(
        self,
        model_conf: DictConfig,
        sources_conf: SourcesConfig | DictConfig | dict[str, Any],
        tasks: Task | list[Task],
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
        self.run_name = run_name

        if not isinstance(sources_conf, SourcesConfig):
            if isinstance(sources_conf, DictConfig):
                sources_conf = OmegaConf.to_container(sources_conf, resolve=True)  # type: ignore[assignment]
            sources_conf = SourcesConfigBuilder.from_config(sources_conf).build()

        self.sources_conf: SourcesConfig = sources_conf

        # source_id -> [source_names] (multiple names may share an id when
        # they are meant to share id-keyed parameters, e.g. 2L_Run2 / 2L_Run3)
        self.source_id_to_names: dict[int, list[str]] = {}
        for s in self.sources_conf.sources:
            self.source_id_to_names.setdefault(s.source_id, []).append(s.name)

        # combined training loss is `sum_t lambda_t x loss_t` where each `lambda_t` is
        # set on the task instance via `Task.loss_lambda`
        self._tasks: list[Task] = [tasks] if isinstance(tasks, Task) else list(tasks)
        if not self._tasks:
            raise ValueError("UnifiedLightningModule requires at least one Task!")

        self.tasks = nn.ModuleList(self._tasks)  # every task carries its own head and loss

        # `source_loss` rebalances gradient mass across sources
        sw_cfg = self.training_conf.get("source_weights", None) if hasattr(self.training_conf, "get") else None
        if sw_cfg is not None:
            if isinstance(sw_cfg, str):
                raise ValueError(
                    f"training.source_weights={sw_cfg!r} not resolved. "
                    "`auto` is resolved by `add_source_weights` before module construction."
                )
            sw_dict = {int(k): float(v) for k, v in dict(sw_cfg).items()}
            self.source_loss: WeightedLossBuffer | None = WeightedLossBuffer(sw_dict)
        else:
            self.source_loss = None

        self.model, _, self._composer_aux = build_backbone(
            model_conf, self.sources_conf, self._tasks, dataset_conf, composer_aux=composer_aux
        )

        # per-block learning-rate scales of a finetune run
        finetune_cfg = self.training_conf.get("finetune", None) if hasattr(self.training_conf, "get") else None
        self._finetune_schedule: FinetuneSchedule | None = None
        if finetune_cfg is not None:
            if OmegaConf.is_config(finetune_cfg):
                finetune_cfg = OmegaConf.to_container(finetune_cfg, resolve=True)

            self._finetune_schedule = FinetuneSchedule.from_yaml(cast(Mapping[str, Any], finetune_cfg), self.model)

        # the head parameters of the tasks with `detach_features`, their gradients are logged and clipped apart
        self._probe_param_ids = find_probe_params(self.model, self._tasks)

        # the validation trackers run and plot every N epochs, `None` never
        self.check_metrics_n_epoch = None if check_metrics_n_epoch is None else int(check_metrics_n_epoch)
        self.plot_metrics_n_epoch = None if plot_metrics_n_epoch is None else int(plot_metrics_n_epoch)
        for name, n_epoch in [
            ("check_metrics_n_epoch", self.check_metrics_n_epoch),
            ("plot_metrics_n_epoch", self.plot_metrics_n_epoch),
        ]:
            if n_epoch is not None and n_epoch < 1:
                raise ValueError(f"Invalid {name}={n_epoch}, must be None or a positive integer.")

        # set in `on_validation_start` from `check_metrics_n_epoch`
        self._track_val = True

        # an `nn.ModuleList` iterates as plain `nn.Module`s, these are `TrackerTask`s
        self.trackers = cast(list[TrackerTask], nn.ModuleList(list(trackers or [])))
        self.plot_dir = plot_dir

        # the trackers stay registered here, the runner hands them the logits and logs them
        self.tracker_runner = TrackerRunner(
            self.trackers,
            self._tasks,
            composition=build_composition(self._tasks, model_conf.get("tracker_composition", None)),
            plot_dir=plot_dir,
            run_name=run_name,
        )
        self.tracker_runner.bind_model(self.model)

        # per-rank running loss for the rel-gen-gap diagnostic
        self._epoch_loss = RunningLoss()

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # persist disk-loaded composer aux so any user can rebuild it
        checkpoint["composer_aux"] = self._composer_aux

        state_dict = checkpoint.get("state_dict")
        if state_dict is not None:
            for key in [k for k in state_dict if k.startswith("trackers.")]:
                del state_dict[key]

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        state_dict = checkpoint.get("state_dict")
        if state_dict is not None:
            for key, value in self.state_dict().items():
                if key.startswith("trackers."):
                    state_dict.setdefault(key, value)

    def forward(
        self,
        batch: dict[str, dict[str, torch.Tensor]],
        source_ids: torch.Tensor | None = None,
        source_name: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return `per_task_logits` keyed by `task.name`."""
        return self.model(batch, source_ids=source_ids, source_name=source_name)

    def _multitask_loss(
        self,
        per_task_logits: dict[str, torch.Tensor],
        view: SourceBatchView,
        stage: str,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sum per-task losses weighted by each task's `loss_lambda`."""
        terms: list[torch.Tensor] = []
        raw_loss_per_task: dict[str, torch.Tensor] = {}

        for task in self._tasks:
            logits = per_task_logits[task.name]
            term = task.loss(logits, view, stage=stage)

            raw_loss_per_task[task.name] = term.detach()
            terms.append(self._weight_task_term(task, term, stage, batch_size=view.y.shape[0]))

        return torch.stack(terms).sum(), raw_loss_per_task

    def _weight_task_term(
        self,
        task: Task,
        term: torch.Tensor,
        stage: str,
        batch_size: int,
    ) -> torch.Tensor:
        """Weight the loss of a task by its task weight.

        A task with a fixed weight gives `loss_lambda * term`. A task with `learnable_weight` uses the uncertainty
        weighting of Kendall et al. (2018): `loss_lambda * (exp(-s) * term + 0.5 * s)`, where `s = log(sigma^2)`
        is a learnable scalar of the task. `loss_lambda` stays a constant factor on top, so a task can still be
        weighted up or down by hand. In training the learnable case also logs `s` and the weight `exp(-s)`.

        Parameters
        ----------
        task : Task
            The task of the loss, with its `loss_lambda` and, if its weight is learnable, its `log_sigma_sq`.
        term : torch.Tensor
            The unweighted loss of the task on one source batch, a scalar.
        stage : str
            The stage of the step: `train`, `val` or `test`.
        batch_size : int
            Number of events of the batch, the weight of the logged values in their epoch mean.

        Returns
        -------
        torch.Tensor
            The weighted loss of the task, a scalar.
        """
        if task.learnable_weight and task.log_sigma_sq is not None:
            s = task.log_sigma_sq
            weighted = task.loss_lambda * (torch.exp(-s) * term + 0.5 * s)
            if stage == "train":
                self.log(
                    f"{stage}_metrics/{task.name}_log_sigma_sq",
                    s.detach(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                    sync_dist=True,
                )
                self.log(
                    f"{stage}_metrics/{task.name}_effective_weight",
                    torch.exp(-s.detach()),
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                    sync_dist=True,
                )
            return weighted

        return task.loss_lambda * term

    def _run_sources(self, batch: Any, stage: str) -> StepOutput:
        """Run the model on every source of a batch and average their losses.

        Parameters
        ----------
        batch : Any
            The payload of the dataloader, see `iter_combined_batch`.
        stage : str
            The stage of the step: `train`, `val` or `test`.

        Returns
        -------
        StepOutput
            The mean loss over the sources, weighted by their events and their source weights, with the
            per-source losses. In validation and test also the views and the logits of the sources.
        """
        loss_terms: list[torch.Tensor] = []
        # per-source effective weight = `bs * src_w` for the cross-source weighted mean
        loss_norms: list[torch.Tensor] = []

        batch_sizes: list[int] = []
        raw_losses: list[dict[str, torch.Tensor]] = []
        views: list[SourceBatchView] = []
        logits: list[dict[str, torch.Tensor]] = []

        name_to_sid = getattr(self.model, "source_name_to_source_id", {})
        name_to_idx = getattr(self.model, "source_name_to_index", {})

        for src_name, src_batch in iter_combined_batch(batch):
            view = unpack_source_batch(
                src_batch,
                source_name=src_name,
                source_id=int(name_to_sid.get(src_name, -1)),
                source_name_index=int(name_to_idx.get(src_name, -1)),
            )

            logits_dict = self.forward(
                view.inputs,
                source_ids=view.source_ids,
                source_name=view.source_name,
            )

            moe_aux = getattr(self.model, "last_moe_aux_loss", None)

            total, raw_loss_per_task = self._multitask_loss(logits_dict, view, stage)

            if moe_aux is not None:
                if stage == "train":
                    total = total + moe_aux

                self.log(
                    f"{stage}_moe/aux_loss_total",
                    moe_aux.detach(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=view.y.shape[0],
                    sync_dist=True,
                )

            bs = view.y.shape[0]

            if self.source_loss is not None:
                src_w = self.source_loss.weights[view.source_name_indices[0]].to(total.dtype)
                norm = src_w * bs
            else:
                norm = total.new_tensor(float(bs))

            loss_terms.append(total * norm)
            loss_norms.append(norm)

            batch_sizes.append(bs)
            raw_losses.append(raw_loss_per_task)

            # logits/views are only used by the val/test metrics and trackers,
            # so skip cloning them on the training path
            if stage != "train":
                logits.append({k: v.detach().clone() for k, v in logits_dict.items()})
                views.append(view)

        norm_sum = torch.stack(loss_norms).sum().clamp_min(torch.finfo(loss_norms[0].dtype).eps)
        loss = torch.stack(loss_terms).sum() / norm_sum

        return StepOutput(loss=loss, batch_sizes=batch_sizes, raw_losses=raw_losses, views=views, logits=logits)

    def _log_losses(self, stage: str, out: StepOutput) -> None:
        """Log the loss of a step and the unweighted loss of every task.

        Parameters
        ----------
        stage : str
            The stage of the step: `train`, `val` or `test`.
        out : StepOutput
            The output of the step, from `_run_sources`.
        """
        self.log(
            f"{stage}_metrics/loss",
            out.loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=stage != "test",
            batch_size=out.n_events,
            sync_dist=True,
        )
        self._log_per_task_losses(stage, out.raw_losses, out.batch_sizes)

    def _log_task_metrics(
        self,
        stage: str,
        logits_dict: dict[str, torch.Tensor],
        view: SourceBatchView,
    ) -> None:
        """Log each task's metrics."""
        bs = view.y.shape[0]

        for task in self._tasks:
            logits = logits_dict[task.name]
            values = task.metrics(logits, view)

            for k, v in values.items():
                self.log(f"{stage}_metrics/{k}", v, batch_size=bs, on_step=False, on_epoch=True, sync_dist=True)

    def _log_per_task_losses(
        self,
        stage: str,
        all_raw_losses: list[dict[str, torch.Tensor]],
        weights: list[int],
    ) -> None:
        """Log each task's individual (unweighted) loss term, averaged over events across sources."""
        if not self._tasks or not all_raw_losses:
            return None

        total_bs = sum(weights)
        if total_bs <= 0:
            return None

        for task in self._tasks:
            per_source: list[torch.Tensor] = []
            for raw_losses, bs in zip(all_raw_losses, weights):
                if task.name not in raw_losses:
                    continue
                per_source.append(raw_losses[task.name] * bs)

            if not per_source:
                continue

            avg = torch.stack(per_source).sum() / max(total_bs, 1)

            self.log(
                f"{stage}_metrics/total_{task.name}_loss",
                avg,
                batch_size=total_bs,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        out = self._run_sources(batch, "train")
        self._epoch_loss.add("train", out.loss, out.n_events)
        self._log_losses("train", out)

        return out.loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        out = self._evaluation_step(batch, "val", track=self._track_val)
        self._epoch_loss.add("val", out.loss, out.n_events)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        self._evaluation_step(batch, "test", track=True)

    def _evaluation_step(self, batch: Any, stage: str, track: bool) -> StepOutput:
        """Run a validation or test step: log its losses and task metrics, and feed the trackers.

        Parameters
        ----------
        batch : Any
            The payload of the dataloader, see `iter_combined_batch`.
        stage : str
            The stage of the step, `val` or `test`.
        track : bool
            Whether the trackers read the logits of this step.

        Returns
        -------
        StepOutput
            The output of the step, from `_run_sources`.
        """
        out = self._run_sources(batch, stage)
        self._log_losses(stage, out)

        for view, logits_dict in zip(out.views, out.logits):
            self._log_task_metrics(stage, logits_dict, view)
            if track:
                self.tracker_runner.update(logits_dict, view)

        return out

    def on_train_start(self) -> None:
        log_model_str(self)

    def on_train_epoch_start(self) -> None:
        self._epoch_loss.reset("train")
        for task in self._tasks:
            set_epoch = getattr(task, "set_training_epoch", None)
            if callable(set_epoch):
                set_epoch(int(self.current_epoch))

    def on_validation_start(self) -> None:
        self._epoch_loss.reset("val")

        self._track_val = self._every_n_epoch(self.check_metrics_n_epoch)

        trainer = self.trainer
        if trainer.state.fn != TrainerFn.FITTING or trainer.sanity_checking or trainer.should_stop:
            epoch_end = True
        else:
            epoch_end = trainer.fit_loop.epoch_loop._num_ready_batches_reached()

        self.tracker_runner.start(epoch_end)

        log_moe_block_metrics(self, self.model, "train")
        log_field_embedder_alphas(self, self.model, "train")

    def on_validation_epoch_end(self) -> None:
        if self._track_val:
            # plots only come on the epochs that also run the trackers
            self.tracker_runner.flush(self, "val", plot=self._every_n_epoch(self.plot_metrics_n_epoch))

        log_moe_block_metrics(self, self.model, "val")
        log_rel_gen_gap(self, self._epoch_loss)

    def on_test_start(self) -> None:
        log_model_str(self)

    def on_test_epoch_start(self) -> None:
        self.tracker_runner.start()

    def on_test_epoch_end(self) -> None:
        self.tracker_runner.flush(self, "test")

    def _every_n_epoch(self, n_epoch: int | None) -> bool:
        """Return whether the current epoch, counted from 1, is a multiple of `n_epoch`. `None` is never."""
        return n_epoch is not None and (self.current_epoch + 1) % n_epoch == 0

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        for name, norm in grad_norms(self.parameters(), self._probe_param_ids, self.device).items():
            self.log(f"train_metrics/{name}", norm, on_step=True, on_epoch=False)

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Clip each stop-gradient probe head as its own group (norm algorithm only).

        Problem: under one global norm clip, a `detach_features` head's spiky gradient
        dominates the total norm and rescales everything else, stealing the classifier's
        step. Solution: one clip group per probe head, so a spike is capped inside the
        head that produced it. Falls back to Lightning's single-group clip without probe
        params or under value clipping (per-element, no cross-coupling).
        """
        if gradient_clip_val is not None and gradient_clip_val <= 0:
            return None

        if (
            gradient_clip_val is None
            or not self._probe_param_ids
            or (gradient_clip_algorithm or "norm").lower() != "norm"
        ):
            self.clip_gradients(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )
            return None

        clip_grad_norms(self.parameters(), self._probe_param_ids, gradient_clip_val)

        return None

    def configure_optimizers(self) -> OptimizerLRScheduler:
        finetune = self._finetune_schedule

        optimizer = build_optimizer(
            self,
            self.training_conf.optimizer,
            prefix_of=None if finetune is None else self._finetune_prefix_of,
        )

        scheduler_cfg = self.training_conf.get("scheduler", None)
        if scheduler_cfg is None:
            if finetune is not None:
                raise ValueError("training.finetune needs `training.scheduler` with `interval: step`.")

            return {"optimizer": optimizer}

        scheduler, interval = build_lr_scheduler(optimizer, scheduler_cfg)

        if finetune is not None:
            if interval != "step":
                raise ValueError(f"training.finetune needs `training.scheduler.interval: step`, got {interval!r}.")

            finetune.scale_learning_rates(scheduler, step=0)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": scheduler_cfg.get("monitor", "val_metrics/loss"),
                "interval": interval,
            },
        }

    def _finetune_prefix_of(self, name: str) -> str:
        """Finetune block of one of this module's parameters, empty outside the backbone."""
        if self._finetune_schedule is None or not name.startswith("model."):
            return ""

        return self._finetune_schedule.prefix_of(name.removeprefix("model."))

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
    sources_conf: SourcesConfig | DictConfig | dict[str, Any],
    dataset_conf: DictConfig,
    run_name: str | None = None,
    plot_dir: str | None = None,
    shared_task_kwargs: Mapping[str, Any] | None = None,
    extra_tasks: list[type[Task]] | None = None,
    extra_trackers: list[type[TrackerTask]] | None = None,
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
    add_weight_head_statistics(model_conf, dataset_conf)

    builder = TasksBuilder.from_model_conf(model_conf)
    if extra_tasks:
        builder.add_tasks(*extra_tasks)

    shared: dict[str, Any] = dict(shared_task_kwargs or {})

    if "loss" not in shared and hasattr(model_conf, "training"):
        global_loss = model_conf.training.get("loss", None)
        if global_loss is not None:
            shared["loss"] = global_loss

    if "classes" not in shared:
        global_classes = model_conf.get("classes", None)
        if global_classes is not None:
            if OmegaConf.is_config(global_classes):
                global_classes = OmegaConf.to_container(global_classes, resolve=True)
            shared["classes"] = list(global_classes)

    # the tasks read the same momentum fields as the particle attention
    if "momentum_unit" not in shared:
        backbone = model_conf.get("backbone", None) or {}
        particle_attention = backbone.get("particle_attention", None) or {}
        momentum_unit = particle_attention.get("momentum_unit", None)
        if momentum_unit is not None:
            shared["momentum_unit"] = str(momentum_unit)

    tasks = builder.build(**shared)

    trackers_cfg = model_conf.get("trackers", None)
    if trackers_cfg is not None and OmegaConf.is_config(trackers_cfg):
        trackers_cfg = OmegaConf.to_container(trackers_cfg, resolve=True)

    trackers = build_trackers(trackers_cfg, extra_trackers=extra_trackers) if trackers_cfg else []

    module = UnifiedLightningModule(
        model_conf=model_conf,
        sources_conf=sources_conf,
        tasks=tasks,
        dataset_conf=dataset_conf,
        run_name=run_name,
        trackers=trackers,
        plot_dir=plot_dir,
        composer_aux=composer_aux,
        check_metrics_n_epoch=check_metrics_n_epoch,
        plot_metrics_n_epoch=plot_metrics_n_epoch,
    )

    return module
