"""The weight-head interface consumed by the composed physical posterior.

The composition at inference is `pi(k|x) ~ q(k|x) * max(w_bar_k(x), eps * f_sk)`, with
`q` the unweighted classifier, `w_bar_k(x)` a conditional-mean MC weight in physical
units, and `f_sk` the per-(source, class) floor scale. Both heads implement the
`WeightHead` protocol: `MeanWeightRegressionTask` (`weight_regression.py`, floor scale
`Z_sk = E[W|s,k]`) and `MDNWeightRegressionTask` (`weight_regression_mdn.py`, floor
scale `lambda_sk = median|W|`).
"""

from typing import Any, Mapping, Protocol, runtime_checkable

import torch
from omegaconf import OmegaConf


class UndefinedSourceRowError(ValueError):
    """A selected `(event, class)` cell carries no resolved value."""


@runtime_checkable
class WeightHead(Protocol):
    """A task whose per-class output is a conditional-mean MC weight in physical units."""

    def predicted_weight_all(self, logits: torch.Tensor, source_name_indices: torch.Tensor | int) -> torch.Tensor:
        """Conditional means `w_bar_k(x)` for every class, `(B, K)`, signed physical units."""
        ...

    def floor_scale_rows(self) -> torch.Tensor | None:
        """Per-(source, class) composition-floor scale `f_sk`, `(S, K)`, or `None` when unresolved."""
        ...

    def floor_scale_valid_rows(self) -> torch.Tensor | None:
        """Optional boolean mask matching `floor_scale_rows`. `None` means every cell is valid."""
        ...

    def predicted_weight_variance_all(
        self,
        logits: torch.Tensor,
        source_name_indices: torch.Tensor | int,
    ) -> torch.Tensor | None:
        """Conditional `Var[W|x,k]`, `(B, K)` physical units squared, or `None` for a point-estimate head."""
        ...

    def label_shift_rows(self) -> torch.Tensor | None:
        """Per-(source, class) `Z_sk = E[W|s,k]` for the `constant_wbar` baseline, `(S, K)`, or `None`.

        Deliberately not `floor_scale_rows`: the MDN floors on `lambda_sk = median|W|`,
        which is a different quantity than `Z_sk`.
        """
        ...

    def label_shift_valid_rows(self) -> torch.Tensor | None:
        """Optional boolean mask matching `label_shift_rows`. `None` means every cell is valid."""
        ...


def unwrap_omegaconf(value: Any) -> Any:
    """`OmegaConf.to_container(resolve=True)` for config nodes, identity otherwise."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def resolve_z_payload(
    z_per_class: Any,
    z_per_source_class: Any,
    z_per_source_class_valid: Any,
    z_source_names: Any,
    *,
    n_classes: int,
    require_positive: bool,
    positivity_hint: str = "",
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, tuple[str, ...]]:
    """Resolve the `Z` payload written by the pre-pass into validated float32 tensors.

    Returns `(pooled (K,), per-source (S, K), validity mask, source names)`.
    `require_positive` enforces finite, strictly positive observed cells.
    """
    z_t: torch.Tensor | None
    if z_per_class is None:
        z_t = None
    elif isinstance(z_per_class, torch.Tensor):
        z_t = z_per_class.detach().clone().to(dtype=torch.float32).reshape(-1)
    else:
        z_t = torch.tensor([float(value) for value in z_per_class], dtype=torch.float32)
    if z_t is not None:
        if z_t.numel() != n_classes:
            raise ValueError(
                f"z_per_class must have length n_classes={n_classes}, got {z_t.numel()}; they must match "
                "(the pre-pass writes one Z_k per class)."
            )
        if require_positive:
            if not bool(torch.isfinite(z_t).all()):
                raise ValueError(f"z_per_class must be finite, got {z_t.tolist()}.")
            if bool((z_t <= 0.0).any()):
                raise ValueError(
                    "z_per_class must be strictly positive (Z_k = E[W|K=k] > 0 by physicality), "
                    f"got {z_t.tolist()}.{positivity_hint}"
                )

    z_source_t: torch.Tensor | None
    if z_per_source_class is None:
        z_source_t = None
    elif isinstance(z_per_source_class, torch.Tensor):
        z_source_t = z_per_source_class.detach().clone().to(dtype=torch.float32)
    else:
        z_source_t = torch.tensor(z_per_source_class, dtype=torch.float32)

    z_valid_t: torch.Tensor | None
    if z_per_source_class_valid is None:
        z_valid_t = None
    elif isinstance(z_per_source_class_valid, torch.Tensor):
        z_valid_t = z_per_source_class_valid.detach().clone().to(dtype=torch.bool)
    else:
        z_valid_t = torch.tensor(z_per_source_class_valid, dtype=torch.bool)

    if z_source_t is not None:
        if z_source_t.dim() != 2 or z_source_t.shape[1] != n_classes:
            raise ValueError(
                f"z_per_source_class must have shape [n_source_names, n_classes={n_classes}], "
                f"got {tuple(z_source_t.shape)}."
            )
        if z_valid_t is None:
            z_valid_t = torch.ones_like(z_source_t, dtype=torch.bool)
        if z_valid_t.shape != z_source_t.shape:
            raise ValueError(
                "z_per_source_class_valid must match z_per_source_class shape, got "
                f"{tuple(z_valid_t.shape)} vs {tuple(z_source_t.shape)}."
            )
        if z_source_names is not None and len(z_source_names) != z_source_t.shape[0]:
            raise ValueError(
                f"z_source_names has {len(z_source_names)} entries but z_per_source_class "
                f"has {z_source_t.shape[0]} rows."
            )
        observed = z_source_t[z_valid_t]
        if require_positive and (not bool(torch.isfinite(observed).all()) or bool((observed <= 0.0).any())):
            raise ValueError("Every observed z_per_source_class cell must be finite and strictly positive.")
    elif z_valid_t is not None:
        raise ValueError("z_per_source_class_valid requires z_per_source_class.")

    return z_t, z_source_t, z_valid_t, tuple(str(value) for value in (z_source_names or ()))


def compose_posterior_logits(
    logits: torch.Tensor,
    log_class_weight: torch.Tensor,
    predicted_mean: torch.Tensor,
    floor: torch.Tensor,
) -> torch.Tensor:
    """The one composition, `z - log(c_sk) + log(max(w_bar, floor))`, shared by wrapper and trackers."""
    return logits - log_class_weight + torch.log(torch.clamp(predicted_mean, min=floor))


def resolve_weight_head(task: Any, task_name: str, known: list[str]) -> WeightHead:
    """Return `task` as a `WeightHead`, or raise naming what is actually wrong."""
    if task is None:
        raise ValueError(f"weight_task={task_name!r} is not a task on this backbone (tasks: {sorted(known)}).")

    members = (
        "predicted_weight_all",
        "predicted_weight_variance_all",
        "floor_scale_rows",
        "floor_scale_valid_rows",
        "label_shift_rows",
        "label_shift_valid_rows",
    )
    missing = [m for m in members if not callable(getattr(task, m, None))]
    if missing:
        raise ValueError(
            f"weight_task={task_name!r} is a {type(task).__name__}, which does not implement the WeightHead "
            f"protocol (missing: {missing}). Use `mean_weight_regression` or `mdn_weight_regression`."
        )

    return task


def pop_shared_task_config(
    cfg: Mapping[str, Any],
    shared: Mapping[str, Any],
    *,
    owner: str,
) -> tuple[dict[str, Any], int, float, bool, str | None]:
    """Pop the `from_config` keys both weight heads share.

    Returns the remaining mutable config dict plus
    `(n_classes, loss_lambda, learnable_weight, task_name)`.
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
        raise ValueError(f"{owner} config must specify `classes` or `n_classes`.")

    loss_lambda = float(out.pop("lambda", 1.0))
    learnable_weight = bool(out.pop("learnable_weight", False))
    raw_task_name = out.pop("task_name", None)
    task_name = str(raw_task_name) if raw_task_name is not None else None

    return out, n_classes, loss_lambda, learnable_weight, task_name


def select_source_rows(
    rows: torch.Tensor,
    source_name_indices: torch.Tensor | int,
    *,
    quantity: str,
    valid_rows: torch.Tensor | None = None,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Select per-source rows from an `(S, K)` table for a pinned source or a batch.

    A single `(1, K)` row is the pooled representation and broadcasts to every
    non-negative index. Any selected `False` validity cell raises.
    """
    if rows.ndim != 2 or rows.shape[0] < 1:
        raise ValueError(f"{quantity} rows must have shape (S, K) with S >= 1, got {tuple(rows.shape)}.")
    if valid_rows is not None and valid_rows.shape != rows.shape:
        raise ValueError(
            f"{quantity} validity rows must match rows, got {tuple(valid_rows.shape)} vs {tuple(rows.shape)}."
        )

    if isinstance(source_name_indices, int):
        if source_name_indices < 0:
            raise ValueError(f"source_name_indices must be non-negative, got {source_name_indices}.")
        row_index = 0 if rows.shape[0] == 1 else source_name_indices
        if row_index >= rows.shape[0]:
            raise ValueError(f"source_name_indices outside {quantity} rows [0, {rows.shape[0]}).")
        selected = rows[row_index].unsqueeze(0)
        selected_valid = None if valid_rows is None else valid_rows[row_index].unsqueeze(0)
    else:
        indices = source_name_indices.long().reshape(-1).to(rows.device)
        if batch_size is not None and indices.numel() != batch_size:
            raise ValueError(f"source_name_indices has {indices.numel()} entries, expected batch size {batch_size}.")
        if bool((indices < 0).any()):
            raise ValueError("source_name_indices must be non-negative.")
        if rows.shape[0] == 1:
            selected = rows.expand(indices.numel(), -1)
            selected_valid = None if valid_rows is None else valid_rows.expand(indices.numel(), -1)
        else:
            if bool((indices >= rows.shape[0]).any()):
                raise ValueError(f"source_name_indices outside {quantity} rows [0, {rows.shape[0]}).")
            selected = rows[indices]
            selected_valid = None if valid_rows is None else valid_rows.to(rows.device)[indices]

    if selected_valid is not None and not bool(selected_valid.all()):
        bad = torch.nonzero(~selected_valid, as_tuple=False)
        preview = [tuple(int(value) for value in pair) for pair in bad[:10].tolist()]
        raise UndefinedSourceRowError(
            f"{quantity} is undefined for selected (event, class) cells {preview}. "
            "Regenerate the MC-weight cache or choose a source with all classes."
        )
    return selected


def resolve_floor_for(
    head: WeightHead,
    task_name: str,
    source_name_indices: torch.Tensor | int,
    *,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Resolve and select physical composition-floor rows for a source/batch."""
    rows = head.floor_scale_rows()
    if rows is None:
        raise ValueError(
            f"weight_task={task_name!r} carries no resolved floor scale, so the composed posterior is "
            f"undefined. Run the pre-pass (`standardize_by_z: true` or `lambda_from_weights: true`)."
        )
    selected = select_source_rows(
        rows,
        source_name_indices,
        quantity=f"weight_task={task_name!r} floor scale",
        valid_rows=head.floor_scale_valid_rows(),
        batch_size=batch_size,
    )
    # the floor is the clamp bound under `log` in `compose_posterior_logits`, so a
    # non-positive cell yields a NaN posterior instead of an error
    usable = torch.isfinite(selected) & (selected > 0.0)
    if not bool(usable.all()):
        raise ValueError(
            f"weight_task={task_name!r} floor scales must be finite and > 0, got "
            f"{selected[~usable].reshape(-1)[:10].tolist()}. Regenerate the weight caches with "
            "`standardize_by_z: true` (mean head) or `lambda_from_weights: true` (MDN head)."
        )
    return selected


def resolve_label_shift_for(
    head: WeightHead,
    task_name: str,
    source_name_indices: torch.Tensor | int,
    *,
    batch_size: int | None = None,
) -> torch.Tensor:
    """Resolve and select label-shift Z rows, raising when unavailable/invalid."""
    rows = head.label_shift_rows()
    if rows is None:
        raise ValueError(
            f"weight_task={task_name!r} carries no label-shift scale Z_k = E[W|s,k]. "
            "Run the unified weight-statistics pre-pass before using constant_wbar."
        )
    return select_source_rows(
        rows,
        source_name_indices,
        quantity=f"weight_task={task_name!r} label-shift scale",
        valid_rows=head.label_shift_valid_rows(),
        batch_size=batch_size,
    )


def detect_weighted_classifier(cls_task: Any) -> list[str]:
    """Return the reasons `cls_task` looks trained weighted, empty when it looks clean.

    The composition assumes `q` is the raw unweighted count posterior. Per-source class
    balancing is the one supported exception (its `log(c_sk)` tilt is subtracted
    exactly). Callers warn rather than raise.
    """
    if cls_task is None:
        return []

    reasons: list[str] = []

    if bool(getattr(cls_task, "use_2d_weights", False)):
        reasons.append("use_2d_weights=true (the per-event 2D weight `w_2d` folded into the loss)")

    loss_params = getattr(cls_task, "loss_params", None) or {}

    if loss_params.get("weight", None) is not None:
        reasons.append("loss.loss_params.weight is set (manual class weights)")

    smoothing = loss_params.get("smoothing", loss_params.get("label_smoothing", None))
    if smoothing is not None:
        try:
            if float(smoothing) > 0.0:
                reasons.append(f"label smoothing={smoothing!r} (recovers the smoothed, not the raw, posterior)")
        except (TypeError, ValueError):
            pass

    loss_name = getattr(cls_task, "loss_name", None)
    if loss_name is not None and "focal" in str(loss_name).lower():
        reasons.append(f"loss_name={loss_name!r} (focal is not strictly proper; its minimiser is not q(k|x))")

    return reasons
