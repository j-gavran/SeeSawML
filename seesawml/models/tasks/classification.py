from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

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
    """Multiclass / binary classification with optional per-event and per-source-class reweighting.

    Two weighting branches are applied per-event inside `loss`:

    * `per_source_class_weight` (per-name, per-class, from `class_weights: auto`)
    * `use_2d_weights` (the per-event weight `w_2d` of `Weights2DProcessor`)

    `source_weights` (per-name gradient balance) is owned by the trainer
    and applied at the cross-source aggregation in `_run_sources`.
    """

    name = "classification"

    per_source_class_weight: torch.Tensor | None

    def __init__(
        self,
        n_classes: int,
        loss_name: str = "ce",
        loss_params: Mapping[str, Any] | None = None,
        use_2d_weights: bool = False,
        loss_lambda: float = 1.0,
        head_config: HeadConfig | None = None,
        learnable_weight: bool = False,
        task_name: str | None = None,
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
        self.use_2d_weights = bool(use_2d_weights)

        self._per_source_mc_weight_yields = per_source_mc_weight_yields

        loss_params_d = dict(loss_params or {})

        # the manual class weights of the loss, `factorized_ce` takes its own `weight` for the split of the signal
        self.manual_class_weight: torch.Tensor | None = None
        if str(loss_name) != "factorized_ce":
            self.manual_class_weight = loss_params_d.get("weight", None)

        if per_source_class_weight is not None and self.manual_class_weight is not None:
            raise ValueError("Pick `class_weights: auto` or a manual dict, not both.")

        # a binary task has one logit, the loss needs one per class
        if str(loss_name) == "factorized_ce":
            if not self.is_multiclass:
                raise ValueError(f"`factorized_ce` needs a multiclass task with 3 or more classes, got {n_classes}.")

            loss_params_d["n_classes"] = self.n_classes

        self.loss_func: Callable[..., torch.Tensor] = select_nn_loss(loss_name, **loss_params_d)

        self.loss_name = str(loss_name)
        self.loss_params: dict[str, Any] = loss_params_d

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
            src_name_idx = view.source_name_indices.long().view(-1)
            target_cls = target.long().view(-1) if self.is_multiclass else view.y.long().view(-1)

            class_weights = self.per_source_class_weight.to(dtype=loss.dtype)[src_name_idx, target_cls]
            loss = loss * class_weights
            weight_for_norm = class_weights

        if self.use_2d_weights:
            if "w_2d" not in view.metadata:
                raise RuntimeError("The batch has no 'w_2d' for use_2d_weights.")

            w = view.metadata["w_2d"].to(dtype)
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
        `use_2d_weights`      bool, default False.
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

        manual_class_weight = loss_name != "factorized_ce" and "weight" in loss_params
        if manual_class_weight and not isinstance(loss_params["weight"], torch.Tensor):
            loss_params["weight"] = torch.tensor(list(loss_params["weight"]), dtype=torch.float32)

        # the config names the signal classes of `factorized_ce`, the loss takes their indices
        if loss_name == "factorized_ce":
            if not classes:
                raise ValueError("`factorized_ce` needs the class names, `classes`, to find its `signal_classes`.")

            indices = []
            for name in loss_params.get("signal_classes", []):
                if str(name) not in classes:
                    raise ValueError(f"Signal class {name!r} is not one of the classes {classes}.")

                indices.append(classes.index(str(name)))

            loss_params["signal_classes"] = indices

        cfg.pop("class_weights", None)

        if "per_source_class_weight" in cfg and OmegaConf.is_config(cfg["per_source_class_weight"]):
            cfg["per_source_class_weight"] = OmegaConf.to_container(cfg["per_source_class_weight"], resolve=True)

        raw_head = cfg.pop("head", None)
        head_config = build_head_config(raw_head) if raw_head is not None else None

        loss_lambda = float(cfg.pop("lambda", 1.0))
        learnable_weight = bool(cfg.pop("learnable_weight", False))
        raw_task_name = cfg.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None
        use_2d_weights = bool(cfg.pop("use_2d_weights", False))

        return cls(
            n_classes=n_classes,
            loss_name=loss_name,
            loss_params=loss_params,
            use_2d_weights=use_2d_weights,
            loss_lambda=loss_lambda,
            head_config=head_config,
            learnable_weight=learnable_weight,
            task_name=task_name,
            **cfg,
        )
