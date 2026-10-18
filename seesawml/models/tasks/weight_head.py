import math
from abc import abstractmethod
from typing import Any, Mapping, Sequence

import torch
from omegaconf import OmegaConf
from torch import nn

from seesawml.models.tasks.base import Task


class WeightHead(Task):
    """A task whose per-class output is a conditional-mean MC weight in physical units.

    The composition at inference is `pi(k|x) ~ q(k|x) * max(w_bar_k(x), eps * f_sk)`, with
    `q` the unweighted classifier, `w_bar_k(x)` a conditional-mean MC weight in physical
    units, and `f_sk` the per-(source, class) floor scale.

    Physical units are the units of the event weight `W` that `WeightsProcessor` reads from
    the ntuple (`eventWeight` by default), so a sum of `W` over events is a weighted yield.
    The heads can train in other units: `W / Z_sk` for the mean head with `standardize_by_z`,
    and `asinh(W / lambda_sk)` for the MDN. The means, variances and scales below are always
    in physical units.

    Shapes use `B` for the batch size, `S` for the number of source names, and `K` for the
    number of classes. An `(S, K)` table has one element per (source, class) pair. Row `s` belongs
    to the source with `source_name_indices == s`.
    """

    n_classes: int
    max_weight_ratio: float | None

    @abstractmethod
    def predicted_weight_all(self, logits: torch.Tensor, source_name_indices: torch.Tensor | int) -> torch.Tensor:
        """Conditional means `w_bar_k(x)` for every class, `(B, K)`, signed physical units."""
        pass

    @abstractmethod
    def floor_scale_rows(self) -> torch.Tensor | None:
        """Per-(source, class) composition-floor scale `f_sk`, `(S, K)`, or `None` when unresolved."""
        pass

    @abstractmethod
    def floor_scale_valid_rows(self) -> torch.Tensor | None:
        """Optional boolean mask matching `floor_scale_rows`. `None` means every element is valid."""
        pass

    @abstractmethod
    def predicted_weight_variance_all(
        self,
        logits: torch.Tensor,
        source_name_indices: torch.Tensor | int,
    ) -> torch.Tensor | None:
        """Conditional `Var[W|x,k]`, `(B, K)` physical units squared, or `None` for a point-estimate head."""
        pass

    @abstractmethod
    def target_weight(self, view: Any) -> torch.Tensor:
        """The weight each event trains towards, `(B,)` physical units: `view.w` with the `max_weight_ratio` cap."""
        pass

    @classmethod
    def _pop_shared_task_config(
        cls,
        cfg: Mapping[str, Any],
        shared: Mapping[str, Any],
    ) -> tuple[dict[str, Any], int, float, bool, str | None]:
        """Pop the `from_config` keys both weight heads share.

        Returns the remaining mutable config dict plus `(n_classes, loss_lambda, learnable_weight, task_name)`.
        """
        out = dict(cfg)
        out.pop("kind", None)
        out.pop("name", None)

        fallback_classes = shared.get("classes")
        classes = list(out.pop("classes", []) or []) or (list(fallback_classes) if fallback_classes else None)

        if classes:
            n_classes = len(classes)
        elif "n_classes" in out:
            n_classes = int(out.pop("n_classes"))
        else:
            raise ValueError(f"{cls.__name__} config must specify `classes` or `n_classes`.")

        loss_lambda = float(out.pop("lambda", 1.0))
        learnable_weight = bool(out.pop("learnable_weight", False))
        raw_task_name = out.pop("task_name", None)
        task_name = str(raw_task_name) if raw_task_name is not None else None

        return out, n_classes, loss_lambda, learnable_weight, task_name

    @staticmethod
    def _resolve_config(value: Any) -> Any:
        """`OmegaConf.to_container(resolve=True)` for config nodes, identity otherwise."""
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
        return value

    @staticmethod
    def lookup_by_source(
        rows: torch.Tensor,
        source_name_indices: torch.Tensor | int,
        valid_rows: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> torch.Tensor:
        """Look up the row of each event's source in an `(S, K)` table, `(B, K)`, or `(1, K)` for one pinned source.

        A single `(1, K)` row is the pooled representation and broadcasts to every
        non-negative index. Any selected `False` validity element raises.
        """
        if rows.ndim != 2 or rows.shape[0] < 1:
            raise ValueError(f"Rows must have shape (S, K) with S >= 1, got {tuple(rows.shape)}.")

        if valid_rows is not None and valid_rows.shape != rows.shape:
            raise ValueError(f"Validity rows must match rows, got {tuple(valid_rows.shape)} vs {tuple(rows.shape)}.")

        if isinstance(source_name_indices, int):
            if source_name_indices < 0:
                raise ValueError(f"source_name_indices must be non-negative, got {source_name_indices}.")

            row_index = 0 if rows.shape[0] == 1 else source_name_indices
            if row_index >= rows.shape[0]:
                raise ValueError(f"source_name_indices outside rows [0, {rows.shape[0]}).")

            selected = rows[row_index].unsqueeze(0)
            selected_valid = None if valid_rows is None else valid_rows[row_index].unsqueeze(0)
        else:
            indices = source_name_indices.long().reshape(-1).to(rows.device)
            if batch_size is not None and indices.numel() != batch_size:
                raise ValueError(
                    f"source_name_indices has {indices.numel()} entries, expected batch size {batch_size}."
                )

            if bool((indices < 0).any()):
                raise ValueError("source_name_indices must be non-negative.")

            if rows.shape[0] == 1:
                selected = rows.expand(indices.numel(), -1)
                selected_valid = None if valid_rows is None else valid_rows.expand(indices.numel(), -1)
            else:
                if bool((indices >= rows.shape[0]).any()):
                    raise ValueError(f"source_name_indices outside rows [0, {rows.shape[0]}).")

                selected = rows[indices]
                selected_valid = None if valid_rows is None else valid_rows.to(rows.device)[indices]

        if selected_valid is not None and not bool(selected_valid.all()):
            bad = torch.nonzero(~selected_valid, as_tuple=False)
            preview = [tuple(int(value) for value in pair) for pair in bad[:10].tolist()]

            raise ValueError(f"Table is undefined for selected (event, class) elements {preview}.")

        return selected


class WeightRegressionManager(nn.Module):
    """Compose the physical posterior from a classifier and a weight head.

    `forward` returns `z - log(c_sk) + log(max(w_bar_k(x), eps * f_sk))`. Its softmax is the
    physical posterior `pi(k|x) ~ w_bar_k(x) q(k|x)`. `c_sk` are the classifier's
    `class_weights: auto` weights, removed exactly because the source is known.
    `InferenceWrapper` runs it for one pinned source, the composed trackers for each event.
    """

    log_class_weight: torch.Tensor
    log_class_weight_valid: torch.Tensor | None
    floor: torch.Tensor
    floor_valid: torch.Tensor | None

    def __init__(self, tasks: Sequence[Task], classifier_task: str, weight_task: str, composition_eps: float) -> None:
        super().__init__()
        if not math.isfinite(composition_eps) or composition_eps <= 0.0:
            raise ValueError(f"composition_eps must be finite and > 0, got {composition_eps}.")

        self.classifier = self.find_task(tasks, classifier_task)
        self.head = self.find_head(tasks, weight_task)
        self._check_classifier()

        n_classes = self.head.n_classes
        # a binary BCE classifier has one logit, `compose` reads it as the two classes `[0, z]`
        is_binary = self.classifier.output_dim == 1 and n_classes == 2
        if self.classifier.output_dim != n_classes and not is_binary:
            raise ValueError(
                f"Classifier has output_dim={self.classifier.output_dim}, the weight head has K={n_classes}."
            )

        # `class_weights: auto` writes 0 for a class a source has no events of, so its
        # `log` is -inf and that source row is marked undefined
        pscw = getattr(self.classifier, "per_source_class_weight", None)
        if pscw is None:
            log_class_weight = torch.zeros(1, n_classes)
        else:
            log_class_weight = torch.log(pscw.detach().to(dtype=torch.float32))

        log_class_weight_valid = torch.isfinite(log_class_weight)
        self.register_buffer("log_class_weight", log_class_weight, persistent=False)
        self.register_buffer(
            "log_class_weight_valid",
            None if bool(log_class_weight_valid.all()) else log_class_weight_valid,
            persistent=False,
        )

        rows = self.head.floor_scale_rows()
        if rows is None:
            raise ValueError(f"weight_task={weight_task!r} carries no resolved floor scale.")

        floor_valid = self.head.floor_scale_valid_rows()
        usable = torch.isfinite(rows) & (rows > 0.0)
        if floor_valid is not None:
            usable = usable | ~floor_valid

        if not bool(usable.all()):
            raise ValueError(f"weight_task={weight_task!r} needs finite floor scales > 0, got {rows[~usable]}.")

        self.register_buffer("floor", float(composition_eps) * rows.detach().to(dtype=torch.float32), persistent=False)
        self.register_buffer("floor_valid", floor_valid, persistent=False)

    @staticmethod
    def find_task(tasks: Sequence[Task], name: str) -> Task:
        """Return the task called `name`."""
        names: list[str] = []
        for task in tasks:
            if task.name == name:
                return task
            names.append(task.name)

        raise ValueError(f"Task {name!r} is not on this model (tasks: {sorted(names)}).")

    @classmethod
    def find_head(cls, tasks: Sequence[Task], name: str) -> WeightHead:
        """Return the weight head called `name`."""
        head = cls.find_task(tasks, name)
        if not isinstance(head, WeightHead):
            raise ValueError(f"weight_task={name!r} is a {type(head).__name__}, not a WeightHead.")

        return head

    def _check_classifier(self) -> None:
        """Raise if the classifier does not learn the unweighted count posterior `q(k|x)`.

        The composition needs a classifier trained without `use_2d_weights`, manual class
        weights, label smoothing or focal loss. `class_weights: auto` is fine, `forward`
        removes its tilt exactly.
        """
        loss_params = getattr(self.classifier, "loss_params", None) or {}
        smoothing = loss_params.get("smoothing", loss_params.get("label_smoothing", 0.0))
        if (
            bool(getattr(self.classifier, "use_2d_weights", False))
            or getattr(self.classifier, "manual_class_weight", None) is not None
            or float(smoothing or 0.0) > 0.0
            or "focal" in str(getattr(self.classifier, "loss_name", "")).lower()
        ):
            raise ValueError(
                f"Classifier task {self.classifier.name!r} must be trained unweighted to compose the posterior."
            )

    def mean_and_floor(
        self,
        per_task_logits: dict[str, torch.Tensor],
        source_name_indices: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the conditional means `w_bar` `(B, K)` and their floor `eps * f_sk` `(B or 1, K)`."""
        w_bar = self.head.predicted_weight_all(per_task_logits[self.head.name], source_name_indices)
        floor = self.head.lookup_by_source(self.floor, source_name_indices, self.floor_valid)
        return w_bar, floor

    def compose(
        self,
        per_task_logits: dict[str, torch.Tensor],
        source_name_indices: torch.Tensor | int,
        w_bar: torch.Tensor,
        floor: torch.Tensor,
    ) -> torch.Tensor:
        """Return `z - log(c_sk) + log(max(w_bar, floor))`, the composed logits `(B, K)`."""
        z = per_task_logits[self.classifier.name]
        if z.shape[-1] == 1:
            # one BCE logit with `sigmoid(z) = p(class 1)` is the softmax form `[0, z]`
            z = torch.cat([torch.zeros_like(z), z], dim=-1)

        log_c = self.head.lookup_by_source(self.log_class_weight, source_name_indices, self.log_class_weight_valid)
        return z - log_c + torch.log(torch.clamp(w_bar, min=floor))

    def forward(
        self, per_task_logits: dict[str, torch.Tensor], source_name_indices: torch.Tensor | int
    ) -> torch.Tensor:
        """Return the composed logits `(B, K)`, their softmax is the physical posterior."""
        w_bar, floor = self.mean_and_floor(per_task_logits, source_name_indices)
        return self.compose(per_task_logits, source_name_indices, w_bar, floor)
