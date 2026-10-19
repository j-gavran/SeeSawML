import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, cast

import lightning as L
import torch
from f9columnar.ml.sources import SourcesConfig, SourcesConfigBuilder
from lightning.pytorch.utilities.types import LRSchedulerTypeUnion, OptimizerLRScheduler
from omegaconf import DictConfig, OmegaConf
from torch import nn

from seesawml.models.components.moe import MoEFFN
from seesawml.models.embeddings.composer import ComposerAux
from seesawml.models.embeddings.embedders import FieldEmbedder
from seesawml.models.model_builder import build_backbone
from seesawml.models.tasks.base import Task, TasksBuilder, WeightedLossBuffer
from seesawml.models.tasks.weight_head import WeightRegressionManager
from seesawml.monitoring.trackers import TrackerTask, build_trackers
from seesawml.training.class_weights import add_class_weights
from seesawml.training.finetune import FinetuneSchedule
from seesawml.training.lr_schedulers import select_nn_lr_scheduler
from seesawml.training.mc_weights import add_mc_weight_yields
from seesawml.training.optimizers import select_nn_optimizer, split_no_decay_param_groups
from seesawml.training.source_weights import add_source_weights
from seesawml.training.z_per_class import add_weight_head_statistics
from seesawml.utils.constants import LAYOUT_KEYS, METADATA_MODALITY
from seesawml.utils.logging import logger


@dataclass(slots=True)
class SourceBatchView:
    """Flat-dict view of one source's batch.

    `inputs` is the model-facing dict-of-dicts (columns + layout siblings).
    `metadata` collects the per-modality metadata (`y`/`w`/`source_id`).

    Per-source identity uses three parallel keys:
    - `source_id` (int) / `source_ids` ([B] tensor): id-keyed model params
      (additive `source_table`, `source_loss`/source_weights buffer).
    - `source_name` (str): per-name composer dispatch (scalers, per-source PLE
      bins, per-source categorical embeddings) and name-keyed logging.
    - `source_name_indices` ([B] tensor): per-NAME index into the
      `[n_source_names, ...]` axis of name-keyed buffers — class_weights
      (each name gets its own inverse-frequency vector) and MoE diagnostics.
    """

    inputs: dict[str, dict[str, torch.Tensor]]
    metadata: dict[str, torch.Tensor]
    reports: Any
    y: torch.Tensor
    w: torch.Tensor
    source_id: int
    source_ids: torch.Tensor
    source_name: str
    source_name_indices: torch.Tensor


def _flatten_modality(triple: tuple[Mapping, Mapping, Mapping]) -> dict[str, torch.Tensor]:
    columns, layout, _ = triple
    out: dict[str, torch.Tensor] = dict(columns)
    if layout:
        for key in LAYOUT_KEYS:
            if key in layout:
                out[key] = layout[key]
    return out


def model_inputs(
    modalities: Mapping[str, Any],
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, torch.Tensor]]:
    """Split one source's collated modalities into the model inputs and the metadata fields (`y`, `w`, `source_id`)."""
    inputs: dict[str, dict[str, torch.Tensor]] = {}
    flat_meta: dict[str, torch.Tensor] = {}

    for name, item in modalities.items():
        if name == METADATA_MODALITY:
            inputs[name] = dict(item[1])
            continue

        columns, layout, meta = item
        inputs[name] = _flatten_modality((columns, layout, meta))
        if meta:
            flat_meta.update(meta)

    return inputs, flat_meta


def unpack_source_batch(
    source_batch: tuple[Mapping[str, Any], dict],
    source_name: str,
    source_id: int,
    source_name_index: int,
) -> SourceBatchView:
    """Convert one source's collate output to a model-ready view.

    Expects the per-source tuple `(modalities_dict, reports)` produced by
    `AwkwardCollate`. Pulls `y`/`w`/`source_id` out of metadata. The
    `source_name` is the per-source CombinedLoader key (one batch -> one source).
    """
    modalities, reports = source_batch

    inputs, flat_meta = model_inputs(modalities)

    for required in ("y", "w", "source_id"):
        if required not in flat_meta:
            raise RuntimeError(f"Source batch metadata is missing {required!r}.")

    src_id = flat_meta["source_id"]
    if src_id.numel() == 0:
        raise RuntimeError("Empty source_id tensor - got an empty batch.")

    source_ids = src_id.to(torch.long)

    return SourceBatchView(
        inputs=inputs,
        metadata=flat_meta,
        reports=reports,
        y=flat_meta["y"].to(torch.long),
        w=flat_meta["w"].to(torch.float32),
        source_id=source_id,
        source_ids=source_ids,
        source_name=source_name,
        source_name_indices=source_ids.new_full(source_ids.shape, int(source_name_index)),
    )


def iter_combined_batch(batch: Any) -> list[tuple[str, tuple[Mapping[str, Any], dict]]]:
    """Normalize a CombinedLoader payload into `(source_name, source_batch)` pairs.

    Lightning passes whatever the dataloader yields. `CombinedLoader` over a
    `{name: DataLoader}` map yields `dict[name, (modalities, reports)]`, the dict
    key is the authoritative per-batch source name (multiple sources may share
    `source_id` but names are unique).
    """
    if isinstance(batch, dict) and batch:
        out: list[tuple[str, tuple[Mapping[str, Any], dict]]] = []
        for name, v in batch.items():
            if v is None:
                continue

            if not isinstance(v, tuple):
                raise RuntimeError(f"Unexpected per-source payload type {type(v).__name__}!")

            out.append((str(name), v))

        if out:
            return out

    if isinstance(batch, tuple) and len(batch) == 2:
        return [("", batch)]

    raise RuntimeError(f"Unexpected batch payload type {type(batch).__name__}!")


class UnifiedLightningModule(L.LightningModule):
    """Unified training loop for source-config CombinedLoader batches.

    For every iteration it splits the payload into per-source batches
    (see `iter_combined_batch`), runs the model once per source,
    and averages losses weighted by event count.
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
            sources_conf = SourcesConfigBuilder.from_config(sources_conf).build()  # type: ignore[arg-type]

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

        # `detach_features` to prevent head's spiky loss
        heads = getattr(self.model, "heads", {})
        self._probe_param_ids: dict[int, str] = {}
        for task in self._tasks:
            if not getattr(task, "detach_features", False) or task.name not in heads:
                continue

            for p in heads[task.name].parameters():
                self._probe_param_ids[id(p)] = task.name

            if task.embedding_residual and not task.detach_embedding_residual:
                logger.warning(f"Task {task.name!r} sets `detach_features` with `detach_embedding_residual: false`.")

        self.trackers: nn.ModuleList = nn.ModuleList(list(trackers or []))
        self.plot_dir = plot_dir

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

        # weight regression tracker setup
        self._tracker_composition: dict[str, WeightRegressionManager] = {}
        composition = model_conf.get("tracker_composition", None)
        if composition is not None:
            unknown = sorted(set(composition) - {"task", "weight_task", "composition_eps"})
            if unknown:
                raise ValueError(f"trackers_config.composition has unknown keys {unknown}.")

            if "weight_task" not in composition:
                raise ValueError("trackers_config.composition needs `weight_task`, the weight head to compose with.")

            classifier_task = str(composition.get("task", "classification"))
            manager = WeightRegressionManager(
                self._tasks,
                classifier_task,
                str(composition["weight_task"]),
                float(composition.get("composition_eps", 1.0e-4)),
            )
            self._tracker_composition[classifier_task] = manager

        # only the trackers with `remove_priors` read the scores corrected by the weight head
        for tracker in self.trackers:
            if not getattr(tracker, "remove_priors", False):
                continue

            task_name = self._resolve_tracker_task_name(tracker)
            if task_name not in self._tracker_composition:
                raise ValueError(
                    f"Tracker {tracker.task_name!r} sets `remove_priors`, which needs a `trackers_config.composition` "
                    f"block for its task {task_name!r}."
                )

            logger.info(
                f"Tracker {tracker.task_name!r} reads the scores of {task_name!r} corrected by the weight head."
            )

        # per-rank running loss for the rel-gen-gap diagnostic
        self._epoch_loss_sum: dict[str, torch.Tensor] = {}
        self._epoch_loss_n: dict[str, int] = {}

        # composer-derived modality_id -> name map
        composer = getattr(self.model, "composer", None)
        modality_registry: dict[str, int] = (
            dict(composer.modality_registry) if composer is not None and hasattr(composer, "modality_registry") else {}
        )
        modality_id_to_name: dict[int, str] = {idx: name for name, idx in modality_registry.items()}

        # per-name index -> source name
        source_index_to_name = {idx: name for name, idx in getattr(self.model, "source_name_to_index", {}).items()}

        # trackers that need a backbone handle and/or source/modality-name maps
        for tracker in self.trackers:
            if hasattr(tracker, "bind_model"):
                tracker.bind_model(self.model)
            if hasattr(tracker, "bind_source_names"):
                tracker.bind_source_names(source_index_to_name)
            if hasattr(tracker, "bind_modality_names"):
                tracker.bind_modality_names(modality_id_to_name)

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
        """Combine a task's raw loss term with its per-task weight.

        Two regimes:

        * `task.learnable_weight = True` -> uncertainty weighting
          (Kendall et al. 2018): `weighted = exp(-s) * term + 0.5 * s`
          where `s = log(sigma^2)` is a learnable scalar. The
          `loss_lambda` is *additionally* applied as a constant prior
          on top, so users can still globally up/down-weight a task.
        * `learnable_weight = False` -> the classic fixed-lambda path
          `weighted = loss_lambda * term`.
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

    def _step(self, batch: Any, stage: str) -> torch.Tensor:
        per_source = iter_combined_batch(batch)

        loss_terms: list[torch.Tensor] = []
        weights: list[int] = []
        # per-source effective weight = `bs * src_w` for the cross-source weighted mean
        loss_norms: list[torch.Tensor] = []

        all_logits: list[dict[str, torch.Tensor]] = []
        all_views: list[SourceBatchView] = []
        all_raw_losses: list[dict[str, torch.Tensor]] = []

        name_to_sid = getattr(self.model, "source_name_to_source_id", {})
        name_to_idx = getattr(self.model, "source_name_to_index", {})

        for src_name, src_batch in per_source:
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
            weights.append(bs)

            all_raw_losses.append(raw_loss_per_task)

            # logits/views are only used by the val/test metric and tracker
            # passes below, so skip cloning them on the training path
            if stage != "train":
                all_logits.append({k: v.detach().clone() for k, v in logits_dict.items()})
                all_views.append(view)

        total_bs = sum(weights)
        norm_sum = torch.stack(loss_norms).sum().clamp_min(torch.finfo(loss_norms[0].dtype).eps)
        loss = torch.stack(loss_terms).sum() / norm_sum

        if stage in ("train", "val"):
            inc = loss.detach() * total_bs
            prev = self._epoch_loss_sum.get(stage)
            self._epoch_loss_sum[stage] = inc if prev is None else prev + inc
            self._epoch_loss_n[stage] = self._epoch_loss_n.get(stage, 0) + total_bs

        if stage == "train":
            self.log(
                "train_metrics/loss",
                loss.detach(),
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=total_bs,
                sync_dist=True,
            )
            self._log_per_task_losses(stage, all_raw_losses, weights)

        elif stage == "val":
            self.log(
                "val_metrics/loss",
                loss,
                batch_size=total_bs,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
            self._log_per_task_losses(stage, all_raw_losses, weights)

            for view, logits_dict in zip(all_views, all_logits):
                self._log_task_metrics("val", logits_dict, view)
                if self._track_val:
                    self._update_trackers(logits_dict, view)

        elif stage == "test":
            self.log("test_metrics/loss", loss, batch_size=total_bs, sync_dist=True)
            self._log_per_task_losses(stage, all_raw_losses, weights)

            for view, logits_dict in zip(all_views, all_logits):
                self._log_task_metrics("test", logits_dict, view)
                self._update_trackers(logits_dict, view)

        return loss

    def _log_task_metrics(
        self,
        stage: str,
        logits_dict: dict[str, torch.Tensor],
        view: SourceBatchView,
    ) -> None:
        """Log each task's metrics."""
        bs = view.y.shape[0]

        on_step = False if stage == "val" else True
        on_epoch = True

        for task in self._tasks:
            logits = logits_dict[task.name]
            values = task.metrics(logits, view)

            for k, v in values.items():
                if stage == "val":
                    self.log(
                        f"val_metrics/{k}",
                        v,
                        batch_size=bs,
                        on_step=on_step,
                        on_epoch=on_epoch,
                        sync_dist=True,
                    )
                else:
                    self.log(f"test_metrics/{k}", v, batch_size=bs, sync_dist=True)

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

    def _resolve_tracker_task_name(self, tracker: Any) -> str:
        """Pick which model task's logits feed `tracker`."""
        bound = getattr(tracker, "bound_task", None)
        if bound is None:
            return self._tasks[0].name

        if bound not in {t.name for t in self._tasks}:
            raise ValueError(
                f"Tracker {tracker.task_name!r}: bound_task {bound!r} not in registered "
                f"tasks {[t.name for t in self._tasks]}."
            )

        return bound

    def _update_trackers(
        self,
        logits: dict[str, torch.Tensor],
        view: SourceBatchView,
    ) -> None:
        # the composed logits `(B, K)` of each classifier, their softmax is the physical posterior
        composed: dict[str, torch.Tensor] = {}

        for tracker in self.trackers:
            task_name = self._resolve_tracker_task_name(tracker)
            if getattr(tracker, "remove_priors", False):
                if task_name not in composed:
                    manager = self._tracker_composition[task_name]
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

    def _remove_class_weights(self, task_name: str, task_logits: torch.Tensor, view: SourceBatchView) -> torch.Tensor:
        """Return the classifier logits without the class weights of its loss, `(B, K)`.

        Their softmax is the posterior of the event counts.
        """
        classifier = WeightRegressionManager.find_task(self._tasks, task_name)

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
        # keep logits that do not have the one column shape
        if task_logits.dim() != 2 or task_logits.shape[-1] != 1:
            return task_logits

        # keep the one logit for the `Binary*` trackers
        if str(getattr(tracker, "kind", "")).startswith("Binary"):
            return task_logits

        # convert the logits only for a classification task that has two classes
        for task in self._tasks:
            if task.name == task_name and getattr(task, "n_classes", None) == 2:
                # the form `[0, x]` is equal to the binary multiclass form:
                # `softmax([0, x]) == [1 - sigmoid(x), sigmoid(x)]`
                return torch.cat([torch.zeros_like(task_logits), task_logits], dim=-1)

        return task_logits

    def _flush_trackers(self, stage: str, plot: bool = True) -> None:
        if not self.trackers:
            return None

        is_rank_zero = bool(getattr(self.trainer, "is_global_zero", True))

        # phase 1 (all ranks, in lockstep)
        for tracker in self.trackers:
            metrics = tracker.compute()

            primary = getattr(tracker, "primary_metric", None)
            for metric_name, value in metrics.items():
                if metric_name == primary:
                    key = f"{stage}_metrics/{tracker.task_name}"
                else:
                    # `_corrected` for a tracker with `remove_priors`, so a copy without it does not collide
                    key = f"{stage}_metrics/{metric_name}{tracker.corrected_suffix}"

                self.log(key, value, on_epoch=True, sync_dist=True)

        # phase 2 (rank 0 only)
        if plot and is_rank_zero and self.plot_dir is not None:
            plot_base = os.path.join(self.plot_dir, self.run_name) if self.run_name else self.plot_dir
            for tracker in self.trackers:
                if tracker.plot_enabled:
                    save_dir = os.path.join(plot_base, tracker.task_name)
                    os.makedirs(save_dir, exist_ok=True)

                    postfix = f"{stage}_epoch_{self.current_epoch}_step_{self.global_step}"
                    tracker.plot(save_dir, postfix=postfix)

                    self._log_tracker_artifact(tracker, save_dir, postfix)

        # reset on every rank so tracker state stays symmetric across ranks and epochs
        for tracker in self.trackers:
            tracker.reset()

    @staticmethod
    def _comet_artifact_name(d: str, path: str, limit: int = 100) -> str:
        """Comet rejects artifact names longer than 100 chars."""
        name = f"{os.path.basename(d)}/{os.path.basename(path)}"
        if len(name) <= limit:
            return name

        name = re.sub(r"_step_\d+", "", name)
        if len(name) <= limit:
            return name

        stem, ext = os.path.splitext(name)
        return stem[: limit - len(ext)] + ext

    def _log_tracker_artifact(self, tracker: Any, save_dir: str, postfix: str) -> None:
        experiment = getattr(self.logger, "experiment", None)
        run_id = getattr(self.logger, "run_id", None)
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
                        experiment.log_image(path, name=self._comet_artifact_name(d, path))
                        continue

                except Exception as exc:
                    logger.warning(f"Tracker {tracker.task_name!r}: failed to upload {path} ({exc})")

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:  # type: ignore[override]
        return self._step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int) -> None:  # type: ignore[override]
        self._step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int) -> None:  # type: ignore[override]
        self._step(batch, "test")

    def on_train_epoch_start(self) -> None:
        self._epoch_loss_sum.pop("train", None)
        self._epoch_loss_n.pop("train", None)
        for task in self._tasks:
            set_epoch = getattr(task, "set_training_epoch", None)
            if callable(set_epoch):
                set_epoch(int(self.current_epoch))

    def on_validation_start(self) -> None:
        self._epoch_loss_sum.pop("val", None)
        self._epoch_loss_n.pop("val", None)

        self._track_val = self._every_n_epoch(self.check_metrics_n_epoch)
        for tracker in self.trackers:
            tracker.reset()

        self._flush_moe_block_metrics("train")
        self._reset_moe_block_metrics()
        self._log_field_embedder_alphas("train")

    def _iter_moe_modules(self) -> Any:
        for name, module in self.model.named_modules():
            if isinstance(module, MoEFFN):
                yield name, module

    def _flush_moe_block_metrics(self, stage: str) -> None:
        """Log per-MoE-block running aux loss + util min/max scalars."""
        for name, moe in self._iter_moe_modules():
            if int(moe._aux_loss_count.item()) == 0:
                continue

            parts = name.split(".")
            if "layers" in parts:
                pos = parts.index("layers") + 1
                idx_str = parts[pos] if pos < len(parts) and parts[pos].isdigit() else parts[pos]
            else:
                idx_str = name.replace(".", "_")

            tag = f"L{idx_str}"

            self.log(
                f"{stage}_moe/{tag}_aux_loss",
                moe.get_aux_loss().detach(),
                on_epoch=True,
                sync_dist=False,
                rank_zero_only=True,
            )

            util = moe.get_expert_utilization().detach()

            # quick collapse-detection summaries:
            # healthy reference: with n_experts=8, top_k=2, expected per-expert
            # util ~ 2/8 = 0.25. Watch util/min - if it heads toward 0 while util/max rises,
            # your router is collapsing onto a few experts and the aux-loss term
            # isn't strong enough - bump aux_loss_coef per-block in YAML
            self.log(
                f"{stage}_moe/{tag}_util_max",
                util.max().detach(),
                on_epoch=True,
                sync_dist=False,
                rank_zero_only=True,
            )
            self.log(
                f"{stage}_moe/{tag}_util_min",
                util.min().detach(),
                on_epoch=True,
                sync_dist=False,
                rank_zero_only=True,
            )

            # per-source per-expert utilization (diagnostic):
            # each row sums to top_k (per-source normalization), so balanced
            # within a source means every expert ~ top_k/n_experts, if
            # global util/min is low but per-source rows are uniform,
            # the router has actually learned content-relevant routing
            # and the global metric is just an artifact of val batch
            # composition
            util_ps = moe.get_expert_utilization_per_source().detach()
            if util_ps.numel() > 0:
                for source_idx in range(util_ps.shape[0]):
                    row = util_ps[source_idx]
                    self.log(
                        f"{stage}_moe/{tag}_src{source_idx}_util_max",
                        row.max().detach(),
                        on_epoch=True,
                        sync_dist=False,
                        rank_zero_only=True,
                    )
                    self.log(
                        f"{stage}_moe/{tag}_src{source_idx}_util_min",
                        row.min().detach(),
                        on_epoch=True,
                        sync_dist=False,
                        rank_zero_only=True,
                    )

    def _reset_moe_block_metrics(self) -> None:
        for _, moe in self._iter_moe_modules():
            moe.reset_aux()

    def _log_field_embedder_alphas(self, stage: str) -> None:
        """Log learnable per-field scalar weights from every `FieldEmbedder`."""
        for _, module in self.model.named_modules():
            if not isinstance(module, FieldEmbedder):
                continue

            if module.per_field_weight is None:
                continue

            for field_name, alpha in module.per_field_weight.items():
                self.log(
                    f"{stage}_field_alpha/{field_name}",
                    alpha.detach(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=False,
                    rank_zero_only=True,
                )

    def _every_n_epoch(self, n_epoch: int | None) -> bool:
        """Return whether the current epoch, counted from 1, is a multiple of `n_epoch`. `None` is never."""
        return n_epoch is not None and (self.current_epoch + 1) % n_epoch == 0

    def on_train_start(self) -> None:
        self._log_model_str_artifact()

    def _split_probe_params(self) -> tuple[list[torch.nn.Parameter], dict[str, list[torch.nn.Parameter]]]:
        """Partition parameters carrying a gradient into (main, per-probe-head) groups."""
        main_params: list[torch.nn.Parameter] = []
        probe_params: dict[str, list[torch.nn.Parameter]] = {}
        for p in self.parameters():
            if p.grad is None:
                continue

            probe_name = self._probe_param_ids.get(id(p))
            if probe_name is None:
                main_params.append(p)
            else:
                probe_params.setdefault(probe_name, []).append(p)
        return main_params, probe_params

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        main_params, probe_params = self._split_probe_params()

        def _group_norm_sq(params: list[torch.nn.Parameter]) -> torch.Tensor:
            total = torch.zeros((), device=self.device)
            for p in params:
                grad = p.grad
                if grad is None:  # `_split_probe_params` already dropped these
                    continue
                total = total + torch.linalg.vector_norm(grad.detach(), 2) ** 2
            return total

        self.log("train_metrics/grad_norm", _group_norm_sq(main_params).sqrt(), on_step=True, on_epoch=False)
        probe_sq = {probe_name: _group_norm_sq(params) for probe_name, params in probe_params.items()}

        # one key per probe head: a shared key would hide which head is spiking
        for probe_name, sq in probe_sq.items():
            self.log(f"train_metrics/grad_norm_probe_{probe_name}", sq.sqrt(), on_step=True, on_epoch=False)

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
        # `<= 0` must be an unconditional no-op HERE, not a delegation: standard
        # Lightning treats it as "clipping off", but Lightning Fabric forwards
        # max_norm straight to `clip_grad_norm_`, which scales every gradient to
        # ~0 at 0 and flips signs for negative values.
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

        main_params, probe_params = self._split_probe_params()

        if main_params:
            torch.nn.utils.clip_grad_norm_(main_params, gradient_clip_val)

        # per head, not one pooled probe group: two probes in one group would rescale
        # each other exactly the way the split keeps them from rescaling the backbone
        for params in probe_params.values():
            torch.nn.utils.clip_grad_norm_(params, gradient_clip_val)

        return None

    def on_test_start(self) -> None:
        self._log_model_str_artifact()

    def _log_model_str_artifact(self) -> None:
        try:
            self.logger.experiment.log_text(  # type: ignore[union-attr]
                self.logger.run_id,  # type: ignore[union-attr]
                str(self),
                "model_str.txt",
            )
        except AttributeError:
            pass

    def on_validation_epoch_end(self) -> None:
        if self._track_val:
            # plots only come on the epochs that also run the trackers
            self._flush_trackers("val", plot=self._every_n_epoch(self.plot_metrics_n_epoch))

        self._flush_moe_block_metrics("val")
        self._reset_moe_block_metrics()
        self._log_rel_gen_gap()

    def _log_rel_gen_gap(self) -> None:
        """Log the relative generalization gap `(val_loss - train_loss) / train_loss`.

        One-number overfitting diagnostic: 0 = val tracks train, 0.1 = val
        is 10% worse, negative = val beats train (typically a regulariser
        Logged once per validation epoch; skipped when either loss is missing or
        train_loss is exactly zero.
        """
        train_sum = self._epoch_loss_sum.get("train")
        val_sum = self._epoch_loss_sum.get("val")
        train_n = self._epoch_loss_n.get("train", 0)
        val_n = self._epoch_loss_n.get("val", 0)

        if train_sum is None or val_sum is None or train_n == 0 or val_n == 0:
            return None

        train_loss = train_sum / train_n
        if float(train_loss) == 0.0:
            return None

        rel_gen_gap = (val_sum / val_n - train_loss) / train_loss
        self.log(
            "val_metrics/relative_generalization_gap",
            rel_gen_gap.detach(),
            prog_bar=False,
            sync_dist=False,
            rank_zero_only=True,
        )

    def on_test_epoch_start(self) -> None:
        for tracker in self.trackers:
            tracker.reset()

    def on_test_epoch_end(self) -> None:
        self._flush_trackers("test")

    def configure_optimizers(self) -> OptimizerLRScheduler:
        opt_cfg = self.training_conf.optimizer

        optimizer_params_src = opt_cfg.get("optimizer_params", None)
        optimizer_params: dict[str, Any] | None = None
        if optimizer_params_src is not None:
            optimizer_params = OmegaConf.to_container(optimizer_params_src, resolve=True)  # type: ignore[assignment]

        no_decay_1d = bool(opt_cfg.get("no_decay_1d", False))
        if optimizer_params is not None and "no_decay_1d" in optimizer_params:
            no_decay_1d = bool(optimizer_params.pop("no_decay_1d")) or no_decay_1d

        is_muon = str(opt_cfg.optimizer_name).lower() == "muon"

        if no_decay_1d or is_muon or self._finetune_schedule is not None:
            wd = float(optimizer_params.get("weight_decay", 0.0)) if optimizer_params else 0.0
            prefix_of = self._finetune_prefix_of if self._finetune_schedule is not None else None
            params_or_groups = split_no_decay_param_groups(
                self,
                weight_decay=wd,
                no_decay_1d=no_decay_1d,
                prefix_of=prefix_of,
                muon=is_muon,
            )
        else:
            params_or_groups = self.parameters()

        optimizer = select_nn_optimizer(
            opt_cfg.optimizer_name,
            params_or_groups,
            optimizer_params,
        )

        scheduler_cfg = self.training_conf.get("scheduler", None)
        if scheduler_cfg is None:
            if self._finetune_schedule is not None:
                raise ValueError("training.finetune needs `training.scheduler` with `interval: step`.")

            return {"optimizer": optimizer}

        scheduler_params_src = scheduler_cfg.get("scheduler_params", None)
        scheduler_params: dict[str, Any] | None = None
        if scheduler_params_src is not None:
            scheduler_params = OmegaConf.to_container(  # type: ignore[assignment]
                scheduler_params_src, resolve=True, throw_on_missing=True
            )

        scheduler = select_nn_lr_scheduler(
            scheduler_cfg.scheduler_name,
            optimizer,
            scheduler_params,
        )

        interval = scheduler_cfg.get("interval", "step")

        required_unit = getattr(scheduler, "STEP_UNIT", None)
        if required_unit is not None and interval != required_unit:
            raise ValueError(
                f"Scheduler {type(scheduler).__name__} declares STEP_UNIT={required_unit!r} "
                f"but Lightning lr_scheduler config has interval={interval!r}. Set "
                f"`scheduler.interval: {required_unit}` in the training YAML."
            )

        if self._finetune_schedule is not None:
            if interval != "step":
                raise ValueError(f"training.finetune needs `training.scheduler.interval: step`, got {interval!r}.")

            self._scale_learning_rates(scheduler, step=0)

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

    def _scale_learning_rates(self, scheduler: LRSchedulerTypeUnion, step: int) -> None:
        """Multiply every group's scheduled learning rate by its finetune scale after `step` optimizer steps."""
        if self._finetune_schedule is None:
            raise RuntimeError("_scale_learning_rates needs a finetune schedule.")

        for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = base_lr * self._finetune_schedule.scale_at(group.get("prefix", ""), step)

        if step == self._finetune_schedule.unfreeze_after_steps:
            logger.info(f"Finetune: {list(self._finetune_schedule.freeze)} unfrozen after {step} optimizer steps.")

    def lr_scheduler_step(self, scheduler: LRSchedulerTypeUnion, metric: Any | None) -> None:
        if self._finetune_schedule is None:
            super().lr_scheduler_step(scheduler, metric)
            return None

        # a recursive torch scheduler reads the current lr, so hand it the unscaled one back first
        for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = base_lr

        super().lr_scheduler_step(scheduler, metric)
        self._scale_learning_rates(scheduler, self.trainer.global_step)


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
