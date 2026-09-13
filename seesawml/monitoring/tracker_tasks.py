import os
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryConfusionMatrix,
    BinaryF1Score,
    BinaryROC,
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)
from torchmetrics.utilities import dim_zero_cat

from seesawml.analysis.significance import binned_significance, compute_signal_score, quantile_bin_edges
from seesawml.models.components.moe import MoEFFN
from seesawml.monitoring.tracker_plotting import (
    REJECTION_WORKING_POINTS,
    compute_rejection_working_points,
    plot_binary_bkg_rej_vs_sig_eff,
    plot_binary_confusion_matrix,
    plot_binary_roc,
    plot_group_one_vs_rest_discriminant,
    plot_group_one_vs_rest_roc,
    plot_group_one_vs_rest_score,
    plot_grouped_multiclass_discriminant,
    plot_grouped_multiclass_score,
    plot_moe_expert_token_fraction_histogram,
    plot_multiclass_confusion_matrix,
    plot_multiclass_model_score,
    plot_multiclass_one_vs_rest_roc,
    plot_multiclass_one_vs_rest_score,
    plot_significance_summary,
    rejection_at_efficiency,
)
from seesawml.monitoring.trackers import TrackerTask
from seesawml.registry import register_tracker
from seesawml.utils.logging import logger


def _state_is_empty(state: Any) -> bool:
    """True if a `cat` list-state holds no samples."""
    if isinstance(state, torch.Tensor):
        return state.numel() == 0
    return len(state) == 0


def _resolve_class_labels(class_labels: Mapping[str, int] | list[str] | None, n_classes: int) -> dict[str, int]:
    """YAML-friendly `classes` into `{name: index}`."""
    if class_labels is None:
        return {f"class_{i}": i for i in range(n_classes)}

    if isinstance(class_labels, list):
        return {str(c): i for i, c in enumerate(class_labels)}

    return dict(class_labels)


def _resolve_optional_class_labels(
    classes: Mapping[str, int] | list[str] | None,
    n_classes: int | None,
) -> dict[str, int]:
    """`classes`/`n_classes` into `{name: index}` WITHOUT a bijection requirement.

    The signal-group trackers use the map only for name -> probability-column
    lookup, so a partial mapping onto a wider softmax is legal here (unlike
    `_resolve_classes`, whose consumers size fixed state from the count).
    """
    resolved_n = int(n_classes) if n_classes is not None else len(classes) if classes is not None else 0
    return _resolve_class_labels(classes, resolved_n)


def _resolve_classes(
    classes: Mapping[str, int] | list[str] | None,
    n_classes: int | None,
    *,
    minimum: int,
    owner: str,
) -> tuple[int, dict[str, int]]:
    """Resolve the `classes` / `n_classes` pair and validate the label bijection."""
    if n_classes is not None:
        resolved_n = int(n_classes)
    elif classes is not None:
        resolved_n = len(classes)
    else:
        resolved_n = 0

    if resolved_n < minimum:
        raise ValueError(f"{owner}: provide non-empty `classes` or n_classes >= {minimum}.")

    class_labels = _resolve_class_labels(classes, resolved_n)
    if sorted(class_labels.values()) != list(range(resolved_n)):
        raise ValueError(f"{owner}: classes must map one-to-one onto indices [0,{resolved_n}), got {class_labels}.")

    return resolved_n, class_labels


def _parse_signal_groups(
    cls_name: str,
    signal_groups: Mapping[str, Mapping[str, list[str]]],
    class_labels: Mapping[str, int],
) -> dict[str, dict[str, list[int]]]:
    """Validate a `signal_groups` mapping and resolve names to class indices."""
    if not signal_groups:
        raise ValueError(f"{cls_name}: `signal_groups` is required and non-empty.")

    parsed: dict[str, dict[str, list[int]]] = {}
    for group_name, spec in signal_groups.items():
        sig_names = list(spec.get("signal", []))
        bkg_names = list(spec.get("background", []))
        if not sig_names or not bkg_names:
            raise ValueError(
                f"{cls_name}: signal group {group_name!r} needs both `signal` and `background` non-empty class lists."
            )

        unknown = set(sig_names + bkg_names) - set(class_labels.keys())
        if unknown:
            raise ValueError(
                f"{cls_name}: signal group {group_name!r} references unknown classes "
                f"{sorted(unknown)} (known: {sorted(class_labels)})."
            )

        sig_idx = [class_labels[c] for c in sig_names]
        bkg_idx = [class_labels[c] for c in bkg_names]
        parsed[str(group_name)] = {"signal": sig_idx, "background": bkg_idx}

    return parsed


def _two_class_signal_score(y_pred: np.ndarray, sig_idx: list[int], bkg_idx: list[int]) -> np.ndarray:
    """ParT-style two-class score `p_S / (p_S + p_B)` for the rejection ROC."""
    sum_sig = y_pred[:, sig_idx].sum(axis=1)
    sum_bkg = y_pred[:, bkg_idx].sum(axis=1)
    return sum_sig / np.clip(sum_sig + sum_bkg, 1e-12, None)


def _working_point_label(working_point: float) -> str:
    """Percent label a working point contributes to its metric key, `0.995` gives `99p5`."""
    percent = round(working_point * 100, 1)
    if percent == int(percent):
        return str(int(percent))
    return str(percent).replace(".", "p")


def _parse_working_points(cls_name: str, working_points: Sequence[float] | None) -> tuple[float, ...]:
    """Validate the fixed signal-efficiency working points, keeping the given order."""
    if working_points is None:
        return REJECTION_WORKING_POINTS

    parsed = tuple(float(wp) for wp in working_points)
    if not parsed:
        raise ValueError(f"{cls_name}: `working_points` must be non-empty when it is set.")

    outside = [wp for wp in parsed if not 0.0 < wp < 1.0]
    if outside:
        raise ValueError(f"{cls_name}: working points {outside} are outside (0, 1).")

    labels = [_working_point_label(wp) for wp in parsed]
    if len(set(labels)) != len(labels):
        raise ValueError("Keep working points 0.1 percent apart.")

    return parsed


@register_tracker
class BinaryROCTrackerTask(TrackerTask):
    """Binary AUROC scalar plus ROC and background-rejection plots."""

    kind = "BinaryROC"

    def __init__(self, name: str = "binary_roc", plot: bool = False) -> None:
        super().__init__(name=name, plot=plot)
        self.auroc = BinaryAUROC()
        self.roc = BinaryROC(thresholds=None)
        self._plot_cache: tuple[np.ndarray, np.ndarray, float] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1))
        target = view.y.detach().long()

        self.auroc.update(probs, target)
        self.roc.update(probs, target)

    def compute(self) -> dict[str, torch.Tensor]:
        auroc_value = self.auroc.compute()
        out: dict[str, torch.Tensor] = {"auroc": auroc_value}

        fpr, tpr, _ = self.roc.compute()
        fpr_np = fpr.detach().cpu().numpy()
        tpr_np = tpr.detach().cpu().numpy()

        # background rejection 1/eps_bkg at fixed signal efficiency working points
        for eff in REJECTION_WORKING_POINTS:
            out[f"bkg_rej_eff{int(round(eff * 100))}"] = torch.tensor(rejection_at_efficiency(fpr_np, tpr_np, eff))

        if self.plot_enabled:
            self._plot_cache = (fpr_np, tpr_np, float(auroc_value))

        return out

    def reset(self) -> None:
        super().reset()
        self.auroc.reset()
        self.roc.reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._plot_cache is None:
            return None

        fpr_np, tpr_np, au_roc = self._plot_cache
        plot_binary_roc(fpr_np, tpr_np, au_roc, save_dir, postfix)
        plot_binary_bkg_rej_vs_sig_eff(fpr_np, tpr_np, save_dir, postfix)


@register_tracker
class BinaryConfusionMatrixTrackerTask(TrackerTask):
    """Binary confusion matrix at threshold 0.5."""

    kind = "BinaryConfusionMatrix"

    def __init__(
        self,
        name: str = "binary_confmat",
        plot: bool = False,
        sig_label: int = 1,
        bkg_label: int = 0,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.cm = BinaryConfusionMatrix()
        self.sig_label = int(sig_label)
        self.bkg_label = int(bkg_label)
        self._plot_cache: np.ndarray | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1))
        self.cm.update(probs, view.y.detach().long())

    def compute(self) -> dict[str, torch.Tensor]:
        cm = self.cm.compute().to(torch.float32)
        if self.plot_enabled:
            self._plot_cache = cm.detach().cpu().numpy().astype(np.int64)

        total = cm.sum().clamp_min(1.0)
        return {"accuracy": (cm[0, 0] + cm[1, 1]) / total}

    def reset(self) -> None:
        super().reset()
        self.cm.reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._plot_cache is None:
            return None

        plot_binary_confusion_matrix(self._plot_cache, self.sig_label, self.bkg_label, save_dir, postfix)


@register_tracker
class BinaryF1ScoreTrackerTask(TrackerTask):
    """Binary F1 score at threshold 0.5."""

    kind = "BinaryF1Score"

    def __init__(self, name: str = "binary_f1", plot: bool = False) -> None:
        super().__init__(name=name, plot=plot)
        self.f1 = BinaryF1Score()

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1))
        self.f1.update(probs, view.y.detach().long())

    def compute(self) -> dict[str, torch.Tensor]:
        return {"f1": self.f1.compute()}

    def reset(self) -> None:
        super().reset()
        self.f1.reset()


@register_tracker
class MulticlassAccuracyTrackerTask(TrackerTask):
    """Multiclass accuracy."""

    kind = "MulticlassAccuracy"

    def __init__(
        self,
        n_classes: int,
        name: str = "multiclass_accuracy",
        plot: bool = False,
        average: str = "macro",
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)

        average = str(average)
        if average not in ("micro", "macro"):
            raise ValueError(f"MulticlassAccuracy: average must be 'micro' or 'macro', got {average!r}.")

        self.acc = MulticlassAccuracy(num_classes=self.n_classes, average=average)  # type: ignore[arg-type]

    def update(self, logits: torch.Tensor, view: Any) -> None:
        self.acc.update(logits.detach(), view.y.detach().long())

    def compute(self) -> dict[str, torch.Tensor]:
        return {"accuracy": self.acc.compute()}

    def reset(self) -> None:
        super().reset()
        self.acc.reset()


@register_tracker
class MulticlassF1ScoreTrackerTask(TrackerTask):
    """Macro-averaged multiclass F1, plus per-class F1 entries."""

    kind = "MulticlassF1Score"

    def __init__(
        self,
        n_classes: int,
        name: str = "multiclass_f1",
        plot: bool = False,
        average: str = "macro",
        per_class: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.average = average
        self.class_labels = _resolve_class_labels(classes, self.n_classes)
        self.f1 = MulticlassF1Score(num_classes=self.n_classes, average=average)  # type: ignore[arg-type]
        self.f1_per_class = MulticlassF1Score(num_classes=self.n_classes, average=None) if per_class else None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_d = logits.detach()
        target = view.y.detach().long()
        self.f1.update(logits_d, target)
        if self.f1_per_class is not None:
            self.f1_per_class.update(logits_d, target)

    def compute(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {"f1": self.f1.compute()}
        if self.f1_per_class is not None:
            per_class = self.f1_per_class.compute()
            for cname, idx in self.class_labels.items():
                out[f"f1_{cname}"] = per_class[idx]
        return out

    def reset(self) -> None:
        super().reset()
        self.f1.reset()
        if self.f1_per_class is not None:
            self.f1_per_class.reset()


@register_tracker
class PerSourceMulticlassF1ScoreTrackerTask(TrackerTask):
    """Macro-averaged multiclass F1, per source name.

    Optionally adds per-class F1 entries when `per_class=True`.
    """

    kind = "PerSourceMulticlassF1Score"

    def __init__(
        self,
        n_classes: int,
        name: str = "per_source_multiclass_f1",
        plot: bool = False,
        average: str = "macro",
        per_class: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.average = average
        self.per_class = bool(per_class)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        # gathered across ranks at compute time
        self.add_state("_logits_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_source_ids", default=[], dist_reduce_fx="cat")

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_d = logits.detach()
        target = view.y.detach().long()
        sids = view.source_name_indices.detach().to(device=logits_d.device, dtype=torch.long)

        self._logits_chunks.append(logits_d)
        self._target_chunks.append(target)
        self._source_ids.append(sids)

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._logits_chunks):
            return {}

        logits_all = dim_zero_cat(self._logits_chunks)
        target_all = dim_zero_cat(self._target_chunks)
        sids_all = dim_zero_cat(self._source_ids)

        out: dict[str, torch.Tensor] = {}
        for sid in torch.unique(sids_all).tolist():
            mask = sids_all == sid
            key = self._key_for(int(sid))

            f1 = MulticlassF1Score(num_classes=self.n_classes, average=self.average, sync_on_compute=False).to(
                logits_all.device
            )  # type: ignore[arg-type]
            f1.update(logits_all[mask], target_all[mask])
            out[key] = f1.compute()

            if self.per_class:
                f1_pc = MulticlassF1Score(num_classes=self.n_classes, average=None, sync_on_compute=False).to(
                    logits_all.device
                )
                f1_pc.update(logits_all[mask], target_all[mask])
                pc = f1_pc.compute()
                for cname, idx in self.class_labels.items():
                    out[f"{cname}_{key}"] = pc[idx]

        return out

    def reset(self) -> None:
        super().reset()


@register_tracker
class MulticlassAUROCTrackerTask(TrackerTask):
    """Macro-averaged multiclass AUROC.

    `multi_class="ovr"` (default) is the torchmetrics one-vs-rest AUROC.
    `"ovo"` averages over class pairs instead, computed with scikit-learn,
    which is the definition the JetClass papers quote. On balanced classes
    the two differ only at the fourth decimal or later.
    """

    kind = "MulticlassAUROC"

    def __init__(
        self,
        n_classes: int,
        name: str = "multiclass_auroc",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
        multi_class: str = "ovr",
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.multi_class = str(multi_class)
        if self.multi_class not in ("ovr", "ovo"):
            raise ValueError(f"MulticlassAUROC: multi_class must be 'ovr' or 'ovo', got {self.multi_class!r}.")

        # the ovo path needs the full probabilities anyway, so it skips the torchmetrics state
        self.auroc = MulticlassAUROC(num_classes=self.n_classes) if self.multi_class == "ovr" else None
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        # gathered across ranks at compute time
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")

        self._plot_cache: tuple[np.ndarray, np.ndarray] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1)
        target = view.y.detach().long()

        if self.auroc is not None:
            self.auroc.update(probs, target)

        if self.multi_class == "ovo" or self.plot_enabled:
            self._probs_chunks.append(probs)
            self._target_chunks.append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        y_pred: np.ndarray | None = None
        y_true: np.ndarray | None = None

        if not _state_is_empty(self._probs_chunks):
            # state is gathered across ranks here
            y_pred = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
            y_true = dim_zero_cat(self._target_chunks).detach().cpu().numpy()
            if self.plot_enabled:
                self._plot_cache = (y_pred, y_true)  # type: ignore[assignment]

        if self.auroc is not None:
            return {"auroc": self.auroc.compute()}

        if y_pred is None or y_true is None:
            return {}

        present = int(np.unique(y_true).size)
        if present < self.n_classes:
            # a short eval (e.g. the sanity check) can miss classes, and sklearn
            # then cannot form every class pair - skip instead of stopping the run
            logger.warning(f"{self.task_name}: only {present} of {self.n_classes} classes are present, skipping.")
            return {}

        value = roc_auc_score(y_true, y_pred, average="macro", multi_class="ovo")
        return {"auroc": torch.tensor(float(value))}

    def reset(self) -> None:
        super().reset()
        if self.auroc is not None:
            self.auroc.reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._plot_cache is None:
            return None

        y_pred, y_true = self._plot_cache

        parent = os.path.dirname(save_dir) or "."
        ovr_dir = os.path.join(parent, "one_vs_rest")
        os.makedirs(ovr_dir, exist_ok=True)

        plot_multiclass_one_vs_rest_roc(y_pred, y_true, self.class_labels, save_dir, postfix)
        plot_multiclass_one_vs_rest_score(y_pred, y_true, self.class_labels, ovr_dir, postfix)

        # with two classes the model score plot repeats the one-vs-rest plot, `p_1 = 1 - p_0`
        if self.n_classes > 2:
            score_dir = os.path.join(parent, "multiclass_score")
            os.makedirs(score_dir, exist_ok=True)
            plot_multiclass_model_score(y_pred, self.class_labels, score_dir, postfix, is_softmax=True)

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        parent = os.path.dirname(save_dir) or "."
        save_dirs = [os.path.join(parent, "one_vs_rest")]

        if self.n_classes > 2:
            save_dirs.append(os.path.join(parent, "multiclass_score"))

        return save_dirs


@register_tracker
class MulticlassConfusionMatrixTrackerTask(TrackerTask):
    """Per-class confusion matrix.

    Emits two plots when `view.w` (MC weights) is available:
      - unweighted: counts per cell (saved under `save_dir`)
      - weighted:   sum-of-MC-weights per cell, cells reflect
                    physical yield so negative-weight MC samples
                    can contribute negatively.
    """

    kind = "MulticlassConfusionMatrix"

    def __init__(
        self,
        n_classes: int,
        name: str = "multiclass_confmat",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.cm = MulticlassConfusionMatrix(num_classes=self.n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        # sum-of-MC-weights confusion matrix, summed across ranks
        self.add_state(
            "_weighted_cm",
            default=torch.zeros(self.n_classes, self.n_classes, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        # 0/1 flag - any rank seeing weights flips it, max acts as logical OR
        self.add_state("_weighted_seen", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="max")

        self._plot_cache: tuple[np.ndarray, np.ndarray | None] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_d = logits.detach()
        target = view.y.detach().long()
        self.cm.update(logits_d, target)

        w = getattr(view, "w", None)
        if w is None:
            return None

        preds = logits_d.argmax(dim=-1).long()
        w_d = w.detach().to(torch.float64).view(-1)
        valid = (target >= 0) & (target < self.n_classes) & (preds >= 0) & (preds < self.n_classes)

        if not valid.any():
            return None

        target_v = target[valid].to(self._weighted_cm.device)
        preds_v = preds[valid].to(self._weighted_cm.device)
        w_v = w_d[valid].to(self._weighted_cm.device)

        self._weighted_cm.index_put_((target_v, preds_v), w_v, accumulate=True)
        self._weighted_seen.fill_(1)

    def compute(self) -> dict[str, torch.Tensor]:
        cm = self.cm.compute().to(torch.float32)
        if self.plot_enabled:
            cm_np = cm.detach().cpu().numpy().astype(np.int64)
            weighted_np = self._weighted_cm.detach().cpu().numpy() if int(self._weighted_seen.item()) > 0 else None
            self._plot_cache = (cm_np, weighted_np)

        diag = torch.diagonal(cm).sum()
        total = cm.sum().clamp_min(1.0)
        return {"accuracy": diag / total}

    def reset(self) -> None:
        super().reset()
        self.cm.reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._plot_cache is None:
            return None

        cm_np, weighted_np = self._plot_cache
        plot_multiclass_confusion_matrix(cm_np, self.class_labels, save_dir, postfix)

        if weighted_np is not None:
            weighted_dir = self._weighted_dir(save_dir)
            os.makedirs(weighted_dir, exist_ok=True)
            plot_multiclass_confusion_matrix(weighted_np, self.class_labels, weighted_dir, postfix, is_weighted=True)

    @staticmethod
    def _weighted_dir(save_dir: str) -> str:
        parent = os.path.dirname(save_dir) or "."
        return os.path.join(parent, "multiclass_confmat_weighted")

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        return [self._weighted_dir(save_dir)]


@register_tracker
class PerSourceMulticlassAUROCTrackerTask(TrackerTask):
    """One-vs-rest multiclass AUROC, computed and plotted per source name.

    Each per-source dataloader yields a batch homogeneous in `view.source_name`,
    so accumulation keys on the name string directly. Sources sharing a
    `source_id` (shared id-keyed model params) still get distinct logging.

    YAML
    ----
    ```yaml
    per_source_multiclass_auroc:
      kind: PerSourceMulticlassAUROC
      n_classes: 9
      classes: *classes              # name -> idx (or ordered list)
      plot: true
      task: classification
    ```
    """

    kind = "PerSourceMulticlassAUROC"

    def __init__(
        self,
        n_classes: int,
        name: str = "per_source_multiclass_auroc",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        # gathered across ranks at compute time
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_source_ids", default=[], dist_reduce_fx="cat")

        self._plot_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1)
        target = view.y.detach().long()
        sids = view.source_name_indices.detach().to(device=probs.device, dtype=torch.long)

        self._probs_chunks.append(probs)
        self._target_chunks.append(target)
        self._source_ids.append(sids)

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._probs_chunks):
            return {}

        probs_all = dim_zero_cat(self._probs_chunks)
        target_all = dim_zero_cat(self._target_chunks)
        sids_all = dim_zero_cat(self._source_ids)

        out: dict[str, torch.Tensor] = {}
        plot_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sid in torch.unique(sids_all).tolist():
            mask = sids_all == sid
            key = self._key_for(int(sid))

            auroc = MulticlassAUROC(num_classes=self.n_classes, sync_on_compute=False).to(probs_all.device)
            auroc.update(probs_all[mask], target_all[mask])
            out[key] = auroc.compute()

            if self.plot_enabled:
                plot_cache[key] = (
                    probs_all[mask].detach().cpu().numpy(),
                    target_all[mask].detach().cpu().numpy(),
                )

        if self.plot_enabled:
            self._plot_cache = plot_cache

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None

        parent = os.path.dirname(save_dir) or "."
        ovr_dir = os.path.join(parent, "per_source_one_vs_rest")
        os.makedirs(ovr_dir, exist_ok=True)

        # with two classes the model score plot repeats the one-vs-rest plot, `p_1 = 1 - p_0`
        score_dir = os.path.join(parent, "per_source_multiclass_score")
        if self.n_classes > 2:
            os.makedirs(score_dir, exist_ok=True)

        for label, (y_pred, y_true) in self._plot_cache.items():
            source_postfix = f"{label}_{postfix}" if postfix else label

            plot_multiclass_one_vs_rest_roc(y_pred, y_true, self.class_labels, save_dir, source_postfix)
            plot_multiclass_one_vs_rest_score(y_pred, y_true, self.class_labels, ovr_dir, source_postfix)

            if self.n_classes > 2:
                plot_multiclass_model_score(y_pred, self.class_labels, score_dir, source_postfix, is_softmax=True)

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        parent = os.path.dirname(save_dir) or "."
        save_dirs = [os.path.join(parent, "per_source_one_vs_rest")]

        if self.n_classes > 2:
            save_dirs.append(os.path.join(parent, "per_source_multiclass_score"))

        return save_dirs


@register_tracker
class PerSourceMulticlassConfusionMatrixTrackerTask(TrackerTask):
    """Per-class confusion matrix, computed and plotted per source name.

    YAML
    ----
    ```yaml
    per_source_multiclass_confmat:
      kind: PerSourceMulticlassConfusionMatrix
      n_classes: 9
      classes: *classes
      plot: true
      task: classification
    ```
    """

    kind = "PerSourceMulticlassConfusionMatrix"

    def __init__(
        self,
        n_classes: int,
        name: str = "per_source_multiclass_confmat",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        # gathered across ranks at compute time, per-source slicing inside compute()
        self.add_state("_logits_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_weight_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_has_weight_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_source_ids", default=[], dist_reduce_fx="cat")

        self._plot_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_d = logits.detach()
        target = view.y.detach().long()
        n = logits_d.shape[0]
        sids = view.source_name_indices.detach().to(device=logits_d.device, dtype=torch.long)

        w = getattr(view, "w", None)
        if w is None:
            weights = torch.zeros(n, dtype=torch.float64, device=logits_d.device)
            has_w = torch.zeros(n, dtype=torch.int64, device=logits_d.device)
        else:
            weights = w.detach().to(torch.float64).view(-1)
            has_w = torch.ones(n, dtype=torch.int64, device=logits_d.device)

        self._logits_chunks.append(logits_d)
        self._target_chunks.append(target)
        self._weight_chunks.append(weights)
        self._has_weight_chunks.append(has_w)
        self._source_ids.append(sids)

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._logits_chunks):
            return {}

        logits_all = dim_zero_cat(self._logits_chunks)
        target_all = dim_zero_cat(self._target_chunks)
        weights_all = dim_zero_cat(self._weight_chunks)
        has_w_all = dim_zero_cat(self._has_weight_chunks)
        sids_all = dim_zero_cat(self._source_ids)

        out: dict[str, torch.Tensor] = {}
        plot_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

        for sid in torch.unique(sids_all).tolist():
            mask = sids_all == sid
            key = self._key_for(int(sid))

            cm = MulticlassConfusionMatrix(num_classes=self.n_classes, sync_on_compute=False).to(logits_all.device)
            cm.update(logits_all[mask], target_all[mask])
            cm_result = cm.compute().to(torch.float32)

            diag = torch.diagonal(cm_result).sum()
            total = cm_result.sum().clamp_min(1.0)
            out[f"accuracy_{key}"] = diag / total

            if self.plot_enabled:
                cm_np = cm_result.detach().cpu().numpy().astype(np.int64)
                weighted_np: np.ndarray | None = None
                if int(has_w_all[mask].max().item()) > 0:
                    weighted_cm = torch.zeros(
                        self.n_classes, self.n_classes, dtype=torch.float64, device=logits_all.device
                    )
                    preds = logits_all[mask].argmax(dim=-1).long()
                    t = target_all[mask]
                    valid = (t >= 0) & (t < self.n_classes) & (preds >= 0) & (preds < self.n_classes)
                    if valid.any():
                        weighted_cm.index_put_((t[valid], preds[valid]), weights_all[mask][valid], accumulate=True)
                        weighted_np = weighted_cm.detach().cpu().numpy()
                plot_cache[key] = (cm_np, weighted_np)

        if self.plot_enabled:
            self._plot_cache = plot_cache

        return out

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._plot_cache:
            return None

        weighted_dir = self._weighted_dir(save_dir)
        weighted_dir_made = False

        for label, (cm_np, weighted_np) in self._plot_cache.items():
            source_postfix = f"{label}_{postfix}" if postfix else label
            plot_multiclass_confusion_matrix(cm_np, self.class_labels, save_dir, source_postfix)

            if weighted_np is None:
                continue

            if not weighted_dir_made:
                os.makedirs(weighted_dir, exist_ok=True)
                weighted_dir_made = True

            plot_multiclass_confusion_matrix(
                weighted_np,
                self.class_labels,
                weighted_dir,
                source_postfix,
                is_weighted=True,
            )

    @staticmethod
    def _weighted_dir(save_dir: str) -> str:
        parent = os.path.dirname(save_dir) or "."
        return os.path.join(parent, "per_source_multiclass_confmat_weighted")

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        return [self._weighted_dir(save_dir)]


@register_tracker
class SignificanceTrackerTask(TrackerTask):
    """Binned Asimov significance per signal group.

    YAML
    ----
    ```yaml
    trackers:
      significance:
        kind: Significance
        classes: *classes              # name -> idx map (or ordered list)
        signal_groups:
          ttH:
            signal:     [ttH_cc, ttH_bb]
            background: [ttbar_bb_HF1b1B, ttbar_bb_HF2bNo1B,
                         ttbar_enhanced_HF1c1C, ttbar_enhanced_HF2cNo1C,
                         ttbar_enhanced_HFlight]
          ttZ:
            signal:     [ttZ_cc, ttZ_bb]
            background: [ttbar_bb_HF1b1B, ttbar_bb_HF2bNo1B,
                         ttbar_enhanced_HF1c1C, ttbar_enhanced_HF2cNo1C,
                         ttbar_enhanced_HFlight]
        n_bins: 50                     # fine pre-merge grid
        neff_threshold: 10.0           # merge until N_eff >= 10 (scale-invariant)
        sb_threshold: 2.0              # and S+B >= 2 nominal MC events
        weight_scale: 1.0              # scale yields entering Z (e.g. lumi correction)
        plot: true
    ```

    Notes
    -----
    The tracker reads MC weights from `view.w` (already populated by the
    pipeline's `WeightsProcessor`). The rebinning criteria are evaluated on
    the unscaled weights, so `neff_threshold` counts effective events and
    `sb_threshold` counts nominal MC events. `weight_scale` is applied only to
    the yields that enter the significance formula, e.g. when the val/test
    split is a fraction of the full sample and `Z` should reflect full-lumi
    yields.
    """

    kind = "Significance"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "significance",
        plot: bool = False,
        n_bins: int = 50,
        weight_scale: float = 1.0,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.signal_groups = _parse_signal_groups(type(self).__name__, signal_groups, self.class_labels)

        self.n_bins = int(n_bins)
        self.weight_scale = float(weight_scale)
        self.neff_threshold = None if neff_threshold is None else float(neff_threshold)
        self.sb_threshold = None if sb_threshold is None else float(sb_threshold)

        # gathered across ranks at compute time
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_weight_chunks", default=[], dist_reduce_fx="cat")

        # group -> binned significance result (cached for plotting)
        self._cached: dict[str, Any] = {}

    def _batch_probs(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Per-batch class probabilities. The composed subclasses override only this."""
        return torch.softmax(logits.detach(), dim=-1)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = self._batch_probs(logits, view)

        self._probs_chunks.append(probs)
        self._target_chunks.append(view.y.detach().long())
        self._weight_chunks.append(view.w.detach().to(torch.float32))

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._probs_chunks):
            return {}

        y_pred = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
        y_true = dim_zero_cat(self._target_chunks).detach().cpu().numpy()
        weights = dim_zero_cat(self._weight_chunks).detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for group_name, idx in self.signal_groups.items():
            sig_idx = idx["signal"]
            bkg_idx = idx["background"]
            group_mask = np.isin(y_true, sig_idx + bkg_idx)

            scores = compute_signal_score(y_pred[group_mask], sig_idx, bkg_idx)
            is_signal = np.isin(y_true[group_mask], sig_idx)
            group_weights = weights[group_mask]

            # Quantile (equal-population) fine grid: scale-invariant, so a physical
            # posterior squeezed near 0 keeps full shape resolution. A uniform (0, 1)
            # grid would collapse it into one bin and degrade Z to pure counting.
            binned = binned_significance(
                scores,
                group_weights,
                is_signal,
                bin_edges=quantile_bin_edges(scores, self.n_bins),
                neff_threshold=self.neff_threshold,
                sb_threshold=self.sb_threshold,
                weight_scale=self.weight_scale,
            )

            out[f"integrated_{group_name}"] = torch.tensor(float(binned.integrated_significance))

            self._cached[group_name] = binned

        return out

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for group_name, binned in self._cached.items():
            plot_significance_summary(
                binned.integrated_significance,
                binned.bin_edges,
                binned.bin_significances,
                group_name,
                save_dir,
                postfix,
            )


@register_tracker
class PerSourceSignificanceTrackerTask(TrackerTask):
    """Binned Asimov `Z`, computed and plotted per source name."""

    kind = "PerSourceSignificance"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "per_source_significance",
        plot: bool = False,
        n_bins: int = 50,
        weight_scale: float = 1.0,
        neff_threshold: float | None = None,
        sb_threshold: float | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.signal_groups = _parse_signal_groups(type(self).__name__, signal_groups, self.class_labels)

        self.n_bins = int(n_bins)
        self.weight_scale = float(weight_scale)
        self.neff_threshold = None if neff_threshold is None else float(neff_threshold)
        self.sb_threshold = None if sb_threshold is None else float(sb_threshold)

        # gathered across ranks at compute time; per-source slicing inside compute()
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_weight_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_source_ids", default=[], dist_reduce_fx="cat")

        # source -> group -> binned significance result
        self._cached: dict[str, dict[str, Any]] = {}

    def _batch_probs(self, logits: torch.Tensor, view: Any) -> torch.Tensor:
        """Per-batch class probabilities. The composed subclasses override only this."""
        return torch.softmax(logits.detach(), dim=-1)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = self._batch_probs(logits, view)

        self._probs_chunks.append(probs)
        self._target_chunks.append(view.y.detach().long())
        self._weight_chunks.append(view.w.detach().to(torch.float32))
        self._source_ids.append(view.source_name_indices.detach().to(device=probs.device, dtype=torch.long))

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._probs_chunks):
            return {}

        probs_all = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
        target_all = dim_zero_cat(self._target_chunks).detach().cpu().numpy()
        weights_all = dim_zero_cat(self._weight_chunks).detach().cpu().numpy()
        sids_all = dim_zero_cat(self._source_ids).detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for sid in np.unique(sids_all).tolist():
            label = self._key_for(int(sid))
            mask = sids_all == sid

            y_pred = probs_all[mask]
            y_true = target_all[mask]
            w = weights_all[mask]

            per_group: dict[str, Any] = {}
            for group_name, idx in self.signal_groups.items():
                sig_idx = idx["signal"]
                bkg_idx = idx["background"]
                group_mask = np.isin(y_true, sig_idx + bkg_idx)

                scores = compute_signal_score(y_pred[group_mask], sig_idx, bkg_idx)
                is_signal = np.isin(y_true[group_mask], sig_idx)
                group_weights = w[group_mask]

                # scale-invariant quantile fine grid, see SignificanceTrackerTask
                binned = binned_significance(
                    scores,
                    group_weights,
                    is_signal,
                    bin_edges=quantile_bin_edges(scores, self.n_bins),
                    neff_threshold=self.neff_threshold,
                    sb_threshold=self.sb_threshold,
                    weight_scale=self.weight_scale,
                )

                out[f"integrated_{group_name}_{label}"] = torch.tensor(float(binned.integrated_significance))

                per_group[group_name] = binned

            self._cached[label] = per_group

        return out

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for label, per_group in self._cached.items():
            for group_name, binned in per_group.items():
                source_postfix = f"{label}_{postfix}" if postfix else label
                plot_significance_summary(
                    binned.integrated_significance,
                    binned.bin_edges,
                    binned.bin_significances,
                    group_name,
                    save_dir,
                    source_postfix,
                )


@register_tracker
class BackgroundRejectionTrackerTask(TrackerTask):
    """Background rejection at fixed signal efficiency, per signal group.

    YAML
    ----
    ```yaml
    trackers:
      background_rejection:
        kind: BackgroundRejection
        classes: *classes
        signal_groups: *signal_groups   # same schema as Significance
        working_points: [0.3, 0.5, 0.77]  # signal efficiencies, omit for the default
        plot: true
    ```
    """

    kind = "BackgroundRejection"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "background_rejection",
        plot: bool = False,
        working_points: Sequence[float] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.signal_groups = _parse_signal_groups(type(self).__name__, signal_groups, self.class_labels)
        self.working_points = _parse_working_points(type(self).__name__, working_points)

        # rejection is unweighted, so no weight state is gathered
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")

        # group -> (fpr, tpr) for the rejection-vs-efficiency curve
        self._cached: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1)
        target = view.y.detach().long()

        self._probs_chunks.append(probs)
        self._target_chunks.append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._probs_chunks):
            return {}

        y_pred = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
        y_true = dim_zero_cat(self._target_chunks).detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for group_name, idx in self.signal_groups.items():
            sig_idx = idx["signal"]
            bkg_idx = idx["background"]

            scores = _two_class_signal_score(y_pred, sig_idx, bkg_idx)
            is_signal = np.isin(y_true, sig_idx)
            in_play = is_signal | np.isin(y_true, bkg_idx)

            fpr, tpr, rej = compute_rejection_working_points(scores[in_play], is_signal[in_play], self.working_points)
            for eff, value in rej.items():
                out[f"rej_eff{_working_point_label(eff)}_{group_name}"] = torch.tensor(value)

            self._cached[group_name] = (fpr, tpr)

        return out

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for group_name, (fpr, tpr) in self._cached.items():
            if fpr.size:
                group_postfix = f"{group_name}_{postfix}" if postfix else group_name
                plot_binary_bkg_rej_vs_sig_eff(fpr, tpr, save_dir, group_postfix, self.working_points)


@register_tracker
class PerSourceBackgroundRejectionTrackerTask(TrackerTask):
    """Background rejection at fixed signal efficiency, computed per source name."""

    kind = "PerSourceBackgroundRejection"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "per_source_background_rejection",
        plot: bool = False,
        working_points: Sequence[float] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)
        self.signal_groups = _parse_signal_groups(type(self).__name__, signal_groups, self.class_labels)
        self.working_points = _parse_working_points(type(self).__name__, working_points)

        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_source_ids", default=[], dist_reduce_fx="cat")

        # source -> group -> (fpr, tpr)
        self._cached: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1)
        target = view.y.detach().long()
        sids = view.source_name_indices.detach().to(device=probs.device, dtype=torch.long)

        self._probs_chunks.append(probs)
        self._target_chunks.append(target)
        self._source_ids.append(sids)

    def compute(self) -> dict[str, torch.Tensor]:
        if _state_is_empty(self._probs_chunks):
            return {}

        probs_all = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
        target_all = dim_zero_cat(self._target_chunks).detach().cpu().numpy()
        sids_all = dim_zero_cat(self._source_ids).detach().cpu().numpy()

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for sid in np.unique(sids_all).tolist():
            label = self._key_for(int(sid))
            mask = sids_all == sid

            y_pred = probs_all[mask]
            y_true = target_all[mask]

            per_group: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for group_name, idx in self.signal_groups.items():
                sig_idx = idx["signal"]
                bkg_idx = idx["background"]

                scores = _two_class_signal_score(y_pred, sig_idx, bkg_idx)
                is_signal = np.isin(y_true, sig_idx)
                in_play = is_signal | np.isin(y_true, bkg_idx)

                fpr, tpr, rej = compute_rejection_working_points(
                    scores[in_play],
                    is_signal[in_play],
                    self.working_points,
                )

                for eff, value in rej.items():
                    out[f"rej_eff{_working_point_label(eff)}_{group_name}_{label}"] = torch.tensor(value)

                per_group[group_name] = (fpr, tpr)

            self._cached[label] = per_group

        return out

    def reset(self) -> None:
        super().reset()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for label, per_group in self._cached.items():
            for group_name, (fpr, tpr) in per_group.items():
                if fpr.size:
                    source_postfix = f"{label}_{postfix}" if postfix else label
                    plot_binary_bkg_rej_vs_sig_eff(
                        fpr,
                        tpr,
                        save_dir,
                        f"{group_name}_{source_postfix}",
                        self.working_points,
                    )


@register_tracker
class GroupedMulticlassScoresTrackerTask(TrackerTask):
    """Per-group multiclass score / discriminant / OVR ROC plots.

    Treats each entry of `signal_groups` as a *signal* set of class names. The
    rest of the classes form the background.

    YAML
    ----
    ```yaml
    trackers:
      grouped_scores:
        kind: GroupedMulticlassScores
        classes: *classes              # name -> idx map (or ordered list)
        signal_groups:
          ttH:  [ttH_cc, ttH_bb]
          ttZ:  [ttZ_cc, ttZ_bb]
        nbins: 100
        plot: true
    ```
    """

    kind = "GroupedMulticlassScores"

    def __init__(
        self,
        signal_groups: Mapping[str, list[str]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "grouped_multiclass_scores",
        plot: bool = False,
        nbins: int = 100,
    ) -> None:
        super().__init__(name=name, plot=plot)

        if not signal_groups:
            raise ValueError(f"{type(self).__name__}: `signal_groups` is required and non-empty.")

        self.class_labels = _resolve_optional_class_labels(classes, n_classes)

        self.signal_groups: dict[str, list[int]] = {}
        for group_name, members in signal_groups.items():
            members_list = list(members)

            unknown = set(members_list) - set(self.class_labels.keys())
            if unknown:
                raise ValueError(
                    f"{type(self).__name__}: signal group {group_name!r} references unknown classes "
                    f"{sorted(unknown)} (known: {sorted(self.class_labels)})."
                )

            idx: list[int] = []
            for m in members_list:
                idx.append(self.class_labels[m])

            if not idx:
                continue

            self.signal_groups[str(group_name)] = idx

        if not self.signal_groups:
            raise ValueError(f"{type(self).__name__}: no resolvable signal groups after class-label lookup.")

        self.nbins = int(nbins)

        # gathered across ranks at compute time
        self.add_state("_probs_chunks", default=[], dist_reduce_fx="cat")
        self.add_state("_target_chunks", default=[], dist_reduce_fx="cat")

        self._plot_cache: tuple[np.ndarray, np.ndarray] | None = None

    def update(self, logits: torch.Tensor, view: Any) -> None:
        if not self.plot_enabled:
            return

        probs = torch.softmax(logits.detach(), dim=-1)
        target = view.y.detach().long()
        self._probs_chunks.append(probs)
        self._target_chunks.append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        if self.plot_enabled and not _state_is_empty(self._probs_chunks):
            y_pred = dim_zero_cat(self._probs_chunks).detach().cpu().numpy()
            y_true = dim_zero_cat(self._target_chunks).detach().cpu().numpy()
            self._plot_cache = (y_pred, y_true)
        return {}

    def reset(self) -> None:
        super().reset()
        self._plot_cache = None

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._plot_cache is None:
            return None

        y_pred, y_true = self._plot_cache

        plot_grouped_multiclass_score(y_pred, y_true, self.signal_groups, save_dir, postfix, nbins=self.nbins)
        plot_grouped_multiclass_discriminant(y_pred, y_true, self.signal_groups, save_dir, postfix, nbins=self.nbins)

        for group_name, member_idx in self.signal_groups.items():
            plot_group_one_vs_rest_score(y_pred, y_true, member_idx, group_name, save_dir, postfix, nbins=self.nbins)
            plot_group_one_vs_rest_roc(y_pred, y_true, member_idx, group_name, save_dir, postfix)
            plot_group_one_vs_rest_discriminant(
                y_pred, y_true, member_idx, group_name, save_dir, postfix, nbins=self.nbins
            )


@register_tracker
class MoEExpertTokenFractionHistogramTrackerTask(TrackerTask):
    """Per-MoE-block per-expert token fraction histogram.

    YAML
    ----
    ```yaml
        moe_expert_histogram:
          kind: MoEExpertHistogram
          plot: true
    ```
    """

    kind = "MoEExpertHistogram"

    def __init__(self, name: str = "moe_expert_histogram", plot: bool = True) -> None:
        super().__init__(name=name, plot=plot)
        self._model_ref: Any = None
        self._modality_names: dict[int, str] | None = None

    def bind_model(self, model: Any) -> None:
        """Trainer hook: stash a reference to the backbone for later read."""
        self._model_ref = model

    def bind_modality_names(self, modality_id_to_name: dict[int, str]) -> None:
        """Trainer hook: per-modality ID -> human-readable modality name map."""
        self._modality_names = dict(modality_id_to_name)

    def _iter_moe_modules(self) -> Any:
        if self._model_ref is None:
            return None

        for name, module in self._model_ref.named_modules():
            if isinstance(module, MoEFFN):
                yield name, module

    def update(self, logits: torch.Tensor, view: Any) -> None:
        return None

    def compute(self) -> dict[str, torch.Tensor]:
        return {}

    def reset(self) -> None:
        super().reset()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or self._model_ref is None:
            return None

        layers: list[dict[str, Any]] = []
        for name, moe in self._iter_moe_modules():
            if int(moe._aux_loss_count.item()) == 0:
                continue

            util_global = moe.get_expert_utilization().detach().cpu().numpy()
            util_per_sm = moe.get_expert_utilization_per_source_per_modality().detach().cpu().numpy()
            sm_count = moe._expert_util_per_source_per_modality_count.detach().cpu().numpy()

            top_k = int(moe.top_k)
            n_experts = int(moe.n_experts)
            expected = float(top_k) / float(max(n_experts, 1))

            layer_index = len(layers)
            parts = name.split(".")
            if "layers" in parts:
                pos = parts.index("layers") + 1
                if pos < len(parts) and parts[pos].isdigit():
                    layer_index = int(parts[pos])

            n_src, n_mod = util_per_sm.shape[0], util_per_sm.shape[1]
            source_keys: list[str] | None = None
            modality_keys: list[str] | None = None
            backbone_source_names = getattr(self._model_ref, "source_names", None)
            if backbone_source_names:
                source_keys = [
                    backbone_source_names[i] if i < len(backbone_source_names) else f"source_{i}" for i in range(n_src)
                ]

            if self._modality_names is not None:
                modality_keys = [self._modality_names.get(i, f"modality_{i}") for i in range(n_mod)]

            layers.append(
                {
                    "layer_index": layer_index,
                    "util_global": util_global,
                    "util_per_source_per_modality": util_per_sm,
                    "sm_token_counts": sm_count,
                    "expected": expected,
                    "source_keys": source_keys,
                    "modality_keys": modality_keys,
                }
            )

        plot_moe_expert_token_fraction_histogram(layers, save_path=save_dir, save_postfix=postfix)
