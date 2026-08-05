from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from omegaconf import OmegaConf

from seesawml.models.tasks.base import (
    HeadConfig,
    Task,
    build_head_config,
)
from seesawml.registry import register_task
from seesawml.training.losses import select_nn_loss


@register_task
class ClassificationTask(Task):
    """Multiclass / binary classification with optional per-event MC + per-source-class reweighting.

    Two weighting branches are applied per-event inside `loss`:

    * `per_source_class_weight` (per-name, per-class, from `class_weights: auto`)
    * `use_mc_weights` (per-event MC weight)

    `source_weights` (per-name gradient balance) is owned by the trainer
    and applied at the cross-source aggregation in `_step`.
    """

    name = "classification"

    mc_norm_clip: torch.Tensor | None
    mc_norm_mean: torch.Tensor | None
    per_source_class_weight: torch.Tensor | None

    def __init__(
        self,
        n_classes: int,
        loss_name: str = "ce",
        loss_params: Mapping[str, Any] | None = None,
        use_mc_weights: bool = False,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
        mc_norm_clip: list[list[float]] | torch.Tensor | None = None,
        mc_norm_mean: list[list[float]] | torch.Tensor | None = None,
        per_source_class_weight: list[list[float]] | torch.Tensor | None = None,
        per_source_mc_weight_yields: dict[str, dict[str, float]] | None = None,
    ) -> None:
        super().__init__(
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
        )
        if n_classes < 2:
            raise ValueError(f"ClassificationTask requires n_classes >= 2, got {n_classes}.")

        self.n_classes = int(n_classes)
        self.is_multiclass = self.n_classes > 2
        self.use_mc_weights = bool(use_mc_weights)

        self._per_source_mc_weight_yields = per_source_mc_weight_yields

        loss_params_d = dict(loss_params or {})
        if per_source_class_weight is not None and loss_params_d.get("weight", None) is not None:
            raise ValueError(
                "ClassificationTask: `per_source_class_weight` and `loss.loss_params.weight` "
                "both set, class weights would apply twice. Pick `class_weights: auto` OR a "
                "manual dict, not both."
            )
        self.loss_func: Callable[..., torch.Tensor] = select_nn_loss(loss_name, **loss_params_d)

        # kept on the task so `detect_weighted_classifier` can warn when a weighted
        # classifier is composed (the composition assumes the raw count posterior)
        self.loss_name = str(loss_name)
        self.loss_params: dict[str, Any] = loss_params_d

        # the per-event raw weight `w` is mapped to `min(|w|, clip[s, c]) / mean_clipped[s, c]`
        # so that within each (source, class) cell the average normalized weight is ~1.0 and
        if self.use_mc_weights and mc_norm_clip is not None and mc_norm_mean is not None:
            clip_t = (
                mc_norm_clip
                if isinstance(mc_norm_clip, torch.Tensor)
                else torch.tensor([list(row) for row in mc_norm_clip], dtype=torch.float32)
            )
            mean_t = (
                mc_norm_mean
                if isinstance(mc_norm_mean, torch.Tensor)
                else torch.tensor([list(row) for row in mc_norm_mean], dtype=torch.float32)
            )
            if clip_t.shape != mean_t.shape:
                raise ValueError(
                    f"mc_norm_clip and mc_norm_mean must have the same shape, "
                    f"got {tuple(clip_t.shape)} vs {tuple(mean_t.shape)}."
                )
            if clip_t.dim() != 2 or clip_t.shape[1] != self.n_classes:
                raise ValueError(
                    f"mc_norm_clip / mc_norm_mean must be `[n_source_names, n_classes={self.n_classes}]`, "
                    f"got shape {tuple(clip_t.shape)}."
                )
            self.register_buffer("mc_norm_clip", clip_t, persistent=False)
            self.register_buffer("mc_norm_mean", mean_t, persistent=False)
        else:
            self.register_buffer("mc_norm_clip", None, persistent=False)
            self.register_buffer("mc_norm_mean", None, persistent=False)

        # per-source class weights (`[n_sources, n_classes]`)
        if per_source_class_weight is not None:
            pscw_t = (
                per_source_class_weight
                if isinstance(per_source_class_weight, torch.Tensor)
                else torch.tensor([list(row) for row in per_source_class_weight], dtype=torch.float32)
            )
            if pscw_t.dim() != 2 or pscw_t.shape[1] != self.n_classes:
                raise ValueError(
                    f"per_source_class_weight must be `[n_sources, n_classes={self.n_classes}]`, "
                    f"got shape {tuple(pscw_t.shape)}."
                )
            self.register_buffer("per_source_class_weight", pscw_t, persistent=False)
        else:
            self.register_buffer("per_source_class_weight", None, persistent=False)

    @property
    def output_dim(self) -> int:
        return self.n_classes if self.is_multiclass else 1

    @property
    def event_yields(self) -> dict[str, dict[str, float]] | None:
        """Return the per-source-class event yields used for MC weighting, if available."""
        return self._per_source_mc_weight_yields

    def loss(self, logits: torch.Tensor, view: Any, stage: str | None = None) -> torch.Tensor:
        dtype = logits.dtype

        if self.is_multiclass:
            preds, target = logits, view.y
        else:
            preds, target = logits.squeeze(-1), view.y.to(dtype)

        loss = self.loss_func(preds, target)

        weight_for_norm: torch.Tensor | None = None

        if self.per_source_class_weight is not None:
            # index by per-event source-NAME index (not source_id): names sharing
            # an id get independent class-balance weights
            src_name_idx = view.source_name_indices.long().view(-1)
            target_cls = target.long().view(-1) if self.is_multiclass else view.y.long().view(-1)

            class_weights = self.per_source_class_weight.to(dtype=loss.dtype)[src_name_idx, target_cls]
            loss = loss * class_weights
            weight_for_norm = class_weights

        if self.use_mc_weights:
            w = view.w.to(dtype)
            if self.mc_norm_clip is not None and self.mc_norm_mean is not None:
                w = torch.abs(w)

                src = view.source_name_indices.long().view(-1)
                target_cls = target.long().view(-1) if self.is_multiclass else view.y.long().view(-1)

                clip = self.mc_norm_clip.to(dtype=loss.dtype)[src, target_cls]
                mean = self.mc_norm_mean.to(dtype=loss.dtype)[src, target_cls]

                w = torch.minimum(w, clip) / mean.clamp_min(1e-8)

            loss = loss * w
            weight_for_norm = w if weight_for_norm is None else weight_for_norm * w

        if weight_for_norm is None:
            return loss.mean()

        return loss.sum() / weight_for_norm.sum().clamp_min(torch.finfo(loss.dtype).eps)

    def metrics(self, logits: torch.Tensor, view: Any) -> dict[str, torch.Tensor]:
        if self.is_multiclass:
            preds = logits.argmax(dim=-1)
        else:
            preds = (logits.squeeze(-1) > 0).to(view.y.dtype)

        return {"accuracy": (preds == view.y).to(logits.dtype).mean()}

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **shared: Any) -> ClassificationTask:
        """Parse a `tasks: [...]` YAML entry into a `ClassificationTask`.

        Recognized keys (all optional except `classes` / `n_classes`):

        `classes`             ordered class-name list - sets `n_classes`.
        `n_classes`           alternative when class names aren't needed.
        `lambda`              per-task loss weight (default 1.0).
        `loss`                `{loss_name, loss_params}` block. Falls back
                              to the global `training.loss` block via the
                              `shared` kwarg.
        `use_mc_weights`      bool, default False.
        `head`                `HeadConfig` block.
        """
        cfg = dict(cfg)
        cfg.pop("kind", None)
        cfg.pop("name", None)

        fallback_classes = shared.get("classes")
        fallback_loss = shared.get("loss")

        classes = list(cfg.pop("classes", []) or []) or (list(fallback_classes) if fallback_classes else None)
        if classes:
            n_classes = len(classes)
        elif "n_classes" in cfg:
            n_classes = int(cfg.pop("n_classes"))
        else:
            raise ValueError("ClassificationTask config must specify `classes` or `n_classes`.")

        loss_block = cfg.pop("loss", None) or fallback_loss
        loss_name: str = "ce"
        loss_params: dict[str, Any] = {}

        if isinstance(loss_block, str):
            loss_name = loss_block

        elif loss_block is not None:
            loss_name = str(loss_block["loss_name"])
            raw_params = loss_block.get("loss_params", None)
            if raw_params is not None:
                if OmegaConf.is_config(raw_params):
                    loss_params = dict(OmegaConf.to_container(raw_params, resolve=True))  # type: ignore[arg-type]
                else:
                    loss_params = dict(raw_params)

        if "weight" in loss_params and not isinstance(loss_params["weight"], torch.Tensor):
            loss_params["weight"] = torch.tensor(list(loss_params["weight"]), dtype=torch.float32)

        cfg.pop("class_weights", None)
        cfg.pop("mc_weight_normalization", None)

        for _norm_key in ("mc_norm_clip", "mc_norm_mean", "per_source_class_weight"):
            if _norm_key in cfg and OmegaConf.is_config(cfg[_norm_key]):
                cfg[_norm_key] = OmegaConf.to_container(cfg[_norm_key], resolve=True)

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        use_mc_weights = bool(cfg.pop("use_mc_weights", False))

        return cls(
            n_classes=n_classes,
            loss_name=loss_name,
            loss_params=loss_params,
            use_mc_weights=use_mc_weights,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            **cfg,
        )
