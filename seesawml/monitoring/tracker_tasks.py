import os
from typing import Any, Mapping

import numpy as np
import torch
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

from seesawml.analysis.significance import binned_significance, compute_signal_score, scan_significance
from seesawml.models.components.moe import MoEFFN
from seesawml.monitoring.tracker_plotting import (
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
)
from seesawml.monitoring.trackers import TrackerTask, register_tracker


def _resolve_class_labels(class_labels: Mapping[str, int] | list[str] | None, n_classes: int) -> dict[str, int]:
    """YAML-friendly `classes` into `{name: index}`."""
    if class_labels is None:
        return {f"class_{i}": i for i in range(n_classes)}

    if isinstance(class_labels, list):
        return {str(c): i for i, c in enumerate(class_labels)}

    return dict(class_labels)


@register_tracker
class BinaryROCTrackerTask(TrackerTask):
    """Binary AUROC scalar plus ROC and background-rejection plots."""

    kind = "BinaryROC"

    def __init__(self, name: str = "binary_roc", plot: bool = False) -> None:
        super().__init__(name=name, plot=plot)
        self.auroc = BinaryAUROC()
        self.roc = BinaryROC(thresholds=None)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1)).cpu()
        target = view.y.detach().cpu().long()
        self.auroc.update(probs, target)
        self.roc.update(probs, target)

    def compute(self) -> dict[str, torch.Tensor]:
        return {"auroc": self.auroc.compute()}

    def reset(self) -> None:
        self.auroc.reset()
        self.roc.reset()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        fpr, tpr, _ = self.roc.compute()
        fpr_np = fpr.cpu().numpy()
        tpr_np = tpr.cpu().numpy()
        au_roc = float(self.auroc.compute())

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

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1)).cpu()
        self.cm.update(probs, view.y.detach().cpu().long())

    def compute(self) -> dict[str, torch.Tensor]:
        cm = self.cm.compute().to(torch.float32)
        total = cm.sum().clamp_min(1.0)
        return {"accuracy": (cm[0, 0] + cm[1, 1]) / total}

    def reset(self) -> None:
        self.cm.reset()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        bcm = self.cm.compute().cpu().numpy().astype(np.int64)
        plot_binary_confusion_matrix(bcm, self.sig_label, self.bkg_label, save_dir, postfix)


@register_tracker
class BinaryF1ScoreTrackerTask(TrackerTask):
    """Binary F1 score at threshold 0.5."""

    kind = "BinaryF1Score"

    def __init__(self, name: str = "binary_f1", plot: bool = False) -> None:
        super().__init__(name=name, plot=plot)
        self.f1 = BinaryF1Score()

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.sigmoid(logits.detach().squeeze(-1)).cpu()
        self.f1.update(probs, view.y.detach().cpu().long())

    def compute(self) -> dict[str, torch.Tensor]:
        return {"f1": self.f1.compute()}

    def reset(self) -> None:
        self.f1.reset()


@register_tracker
class MulticlassAccuracyTrackerTask(TrackerTask):
    """Plain multiclass accuracy (top-1)."""

    kind = "MulticlassAccuracy"

    def __init__(self, n_classes: int, name: str = "multiclass_accuracy", plot: bool = False) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.acc = MulticlassAccuracy(num_classes=self.n_classes)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        self.acc.update(logits.detach().cpu(), view.y.detach().cpu().long())

    def compute(self) -> dict[str, torch.Tensor]:
        return {"accuracy": self.acc.compute()}

    def reset(self) -> None:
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
        logits_cpu = logits.detach().cpu()
        target = view.y.detach().cpu().long()
        self.f1.update(logits_cpu, target)
        if self.f1_per_class is not None:
            self.f1_per_class.update(logits_cpu, target)

    def compute(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {"f1": self.f1.compute()}
        if self.f1_per_class is not None:
            per_class = self.f1_per_class.compute()
            for cname, idx in self.class_labels.items():
                out[f"f1_{cname}"] = per_class[idx]
        return out

    def reset(self) -> None:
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

        self._f1s: dict[str, MulticlassF1Score] = {}
        self._f1s_per_class: dict[str, MulticlassF1Score] = {}

    def _get_f1(self, key: str) -> MulticlassF1Score:
        if key not in self._f1s:
            self._f1s[key] = MulticlassF1Score(num_classes=self.n_classes, average=self.average)  # type: ignore[arg-type]
        return self._f1s[key]

    def _get_f1_per_class(self, key: str) -> MulticlassF1Score:
        if key not in self._f1s_per_class:
            self._f1s_per_class[key] = MulticlassF1Score(num_classes=self.n_classes, average=None)
        return self._f1s_per_class[key]

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_cpu = logits.detach().cpu()
        target = view.y.detach().cpu().long()

        key = view.source_name or f"source_{view.source_id}"
        self._get_f1(key).update(logits_cpu, target)
        if self.per_class:
            self._get_f1_per_class(key).update(logits_cpu, target)

    def compute(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {key: m.compute() for key, m in self._f1s.items()}
        if self.per_class:
            for key, m in self._f1s_per_class.items():
                per = m.compute()
                for cname, idx in self.class_labels.items():
                    out[f"{cname}_{key}"] = per[idx]
        return out

    def reset(self) -> None:
        for m in self._f1s.values():
            m.reset()
        for m in self._f1s_per_class.values():
            m.reset()


@register_tracker
class MulticlassAUROCTrackerTask(TrackerTask):
    """One-vs-rest multiclass AUROC."""

    kind = "MulticlassAUROC"

    def __init__(
        self,
        n_classes: int,
        name: str = "multiclass_auroc",
        plot: bool = False,
        classes: Mapping[str, int] | list[str] | None = None,
    ) -> None:
        super().__init__(name=name, plot=plot)
        self.n_classes = int(n_classes)
        self.auroc = MulticlassAUROC(num_classes=self.n_classes)
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

        self._probs_chunks: list[torch.Tensor] = []
        self._target_chunks: list[torch.Tensor] = []

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1).cpu()
        target = view.y.detach().cpu().long()
        self.auroc.update(probs, target)

        if self.plot_enabled:
            self._probs_chunks.append(probs)
            self._target_chunks.append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        return {"auroc": self.auroc.compute()}

    def reset(self) -> None:
        self.auroc.reset()
        self._probs_chunks.clear()
        self._target_chunks.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._probs_chunks:
            return None

        y_pred = torch.cat(self._probs_chunks, dim=0).numpy()
        y_true = torch.cat(self._target_chunks, dim=0).numpy()

        parent = os.path.dirname(save_dir) or "."
        score_dir = os.path.join(parent, "multiclass_score")
        ovr_dir = os.path.join(parent, "one_vs_rest")
        os.makedirs(score_dir, exist_ok=True)
        os.makedirs(ovr_dir, exist_ok=True)

        plot_multiclass_one_vs_rest_roc(y_pred, y_true, self.class_labels, save_dir, postfix)
        plot_multiclass_model_score(y_pred, self.class_labels, score_dir, postfix, is_softmax=True)
        plot_multiclass_one_vs_rest_score(y_pred, y_true, self.class_labels, ovr_dir, postfix)

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        parent = os.path.dirname(save_dir) or "."
        return [os.path.join(parent, "multiclass_score"), os.path.join(parent, "one_vs_rest")]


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
        self._weighted_cm = torch.zeros(self.n_classes, self.n_classes, dtype=torch.float64)
        self._weighted_seen = False
        self.class_labels = _resolve_class_labels(classes, self.n_classes)

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_cpu = logits.detach().cpu()
        target = view.y.detach().cpu().long()
        self.cm.update(logits_cpu, target)

        w = getattr(view, "w", None)
        if w is None:
            return None

        preds = logits_cpu.argmax(dim=-1).long()
        w_cpu = w.detach().cpu().to(torch.float64).view(-1)
        valid = (target >= 0) & (target < self.n_classes) & (preds >= 0) & (preds < self.n_classes)

        if not valid.any():
            return None

        self._weighted_cm.index_put_(
            (target[valid], preds[valid]),
            w_cpu[valid],
            accumulate=True,
        )
        self._weighted_seen = True

    def compute(self) -> dict[str, torch.Tensor]:
        cm = self.cm.compute().to(torch.float32)
        diag = torch.diagonal(cm).sum()
        total = cm.sum().clamp_min(1.0)
        return {"accuracy": diag / total}

    def reset(self) -> None:
        self.cm.reset()
        self._weighted_cm.zero_()
        self._weighted_seen = False

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled:
            return None

        cm = self.cm.compute().cpu().numpy().astype(np.int64)
        plot_multiclass_confusion_matrix(cm, self.class_labels, save_dir, postfix)

        if self._weighted_seen:
            weighted_dir = self._weighted_dir(save_dir)
            os.makedirs(weighted_dir, exist_ok=True)
            cm_w = self._weighted_cm.cpu().numpy()
            plot_multiclass_confusion_matrix(cm_w, self.class_labels, weighted_dir, postfix, is_weighted=True)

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

        self._aurocs: dict[str, MulticlassAUROC] = {}
        self._probs: dict[str, list[torch.Tensor]] = {}
        self._targets: dict[str, list[torch.Tensor]] = {}

    def _get_auroc(self, key: str) -> MulticlassAUROC:
        if key not in self._aurocs:
            self._aurocs[key] = MulticlassAUROC(num_classes=self.n_classes)
        return self._aurocs[key]

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1).cpu()
        target = view.y.detach().cpu().long()

        key = view.source_name or f"source_{view.source_id}"
        self._get_auroc(key).update(probs, target)
        if self.plot_enabled:
            self._probs.setdefault(key, []).append(probs)
            self._targets.setdefault(key, []).append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        return {key: m.compute() for key, m in self._aurocs.items()}

    def reset(self) -> None:
        for m in self._aurocs.values():
            m.reset()
        self._probs.clear()
        self._targets.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._probs:
            return None

        parent = os.path.dirname(save_dir) or "."
        score_dir = os.path.join(parent, "per_source_multiclass_score")
        ovr_dir = os.path.join(parent, "per_source_one_vs_rest")
        os.makedirs(score_dir, exist_ok=True)
        os.makedirs(ovr_dir, exist_ok=True)

        for label, chunks in self._probs.items():
            if not chunks:
                continue

            y_pred = torch.cat(chunks, dim=0).numpy()
            y_true = torch.cat(self._targets[label], dim=0).numpy()
            source_postfix = f"{label}_{postfix}" if postfix else label

            plot_multiclass_one_vs_rest_roc(y_pred, y_true, self.class_labels, save_dir, source_postfix)
            plot_multiclass_model_score(y_pred, self.class_labels, score_dir, source_postfix, is_softmax=True)
            plot_multiclass_one_vs_rest_score(y_pred, y_true, self.class_labels, ovr_dir, source_postfix)

    def extra_save_dirs(self, save_dir: str) -> list[str]:
        parent = os.path.dirname(save_dir) or "."
        return [
            os.path.join(parent, "per_source_multiclass_score"),
            os.path.join(parent, "per_source_one_vs_rest"),
        ]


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

        self._cms: dict[str, MulticlassConfusionMatrix] = {}
        self._weighted_cms: dict[str, torch.Tensor] = {}

    def _get_cm(self, key: str) -> MulticlassConfusionMatrix:
        if key not in self._cms:
            self._cms[key] = MulticlassConfusionMatrix(num_classes=self.n_classes)
        return self._cms[key]

    def _get_weighted_cm(self, key: str) -> torch.Tensor:
        if key not in self._weighted_cms:
            self._weighted_cms[key] = torch.zeros(self.n_classes, self.n_classes, dtype=torch.float64)
        return self._weighted_cms[key]

    def update(self, logits: torch.Tensor, view: Any) -> None:
        logits_cpu = logits.detach().cpu()
        target = view.y.detach().cpu().long()

        key = view.source_name or f"source_{view.source_id}"
        self._get_cm(key).update(logits_cpu, target)

        w = getattr(view, "w", None)
        if w is None:
            return

        w_cpu = w.detach().cpu().to(torch.float64).view(-1)
        preds = logits_cpu.argmax(dim=-1).long()
        valid = (target >= 0) & (target < self.n_classes) & (preds >= 0) & (preds < self.n_classes)
        if not valid.any():
            return

        self._get_weighted_cm(key).index_put_(
            (target[valid], preds[valid]),
            w_cpu[valid],
            accumulate=True,
        )

    def compute(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for label, cm_t in self._cms.items():
            cm = cm_t.compute().to(torch.float32)
            diag = torch.diagonal(cm).sum()
            total = cm.sum().clamp_min(1.0)
            out[f"accuracy_{label}"] = diag / total
        return out

    def reset(self) -> None:
        for cm in self._cms.values():
            cm.reset()

        for cm_w in self._weighted_cms.values():
            cm_w.zero_()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cms:
            return None

        weighted_dir = self._weighted_dir(save_dir)
        weighted_dir_made = False

        for label, cm_t in self._cms.items():
            cm = cm_t.compute().cpu().numpy().astype(np.int64)
            source_postfix = f"{label}_{postfix}" if postfix else label
            plot_multiclass_confusion_matrix(cm, self.class_labels, save_dir, source_postfix)

            cm_w_t = self._weighted_cms.get(label)
            if cm_w_t is None or torch.count_nonzero(cm_w_t).item() == 0:
                continue

            if not weighted_dir_made:
                os.makedirs(weighted_dir, exist_ok=True)
                weighted_dir_made = True

            plot_multiclass_confusion_matrix(
                cm_w_t.cpu().numpy(),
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
    """Asimov significance vs threshold + binned significance, per signal group.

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
        n_bins: 10
        weight_scale: 1.0              # multiply per-event w (e.g. lumi correction)
        plot: true
    ```

    Notes
    -----
    The tracker reads MC weights from `view.w` (already populated by the
    pipeline's `WeightsProcessor`). Multiply by `weight_scale` if your
    val/test split is a fraction of the full sample and you want the
    significance to reflect full-lumi yields.
    """

    kind = "Significance"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "significance",
        plot: bool = False,
        n_bins: int = 10,
        weight_scale: float = 1.0,
    ) -> None:
        super().__init__(name=name, plot=plot)

        if not signal_groups:
            raise ValueError(f"{type(self).__name__}: `signal_groups` is required and non-empty.")

        # `n_classes` is optional - if absent we infer it from `classes` / the first batch's logits dimension
        if n_classes is not None:
            resolved_n = int(n_classes)
        elif classes is not None:
            resolved_n = len(classes)
        else:
            resolved_n = 0

        self.class_labels = _resolve_class_labels(classes, resolved_n)

        # `signal_groups[group] = {signal: [...], background: [...]}`
        # validate names match `class_labels` and pre-resolve to indices
        self.signal_groups: dict[str, dict[str, list[int]]] = {}
        for group_name, spec in signal_groups.items():
            sig_names = list(spec.get("signal", []))
            bkg_names = list(spec.get("background", []))
            if not sig_names or not bkg_names:
                raise ValueError(
                    f"{type(self).__name__}: signal group {group_name!r} needs both "
                    "`signal` and `background` non-empty class lists."
                )

            sig_idx = [self.class_labels[c] for c in sig_names if c in self.class_labels]
            bkg_idx = [self.class_labels[c] for c in bkg_names if c in self.class_labels]

            unknown = set(sig_names + bkg_names) - set(self.class_labels.keys())
            if unknown:
                raise ValueError(
                    f"{type(self).__name__}: signal group {group_name!r} references unknown classes "
                    f"{sorted(unknown)} (known: {sorted(self.class_labels)})."
                )

            self.signal_groups[str(group_name)] = {"signal": sig_idx, "background": bkg_idx}

        self.n_bins = int(n_bins)
        self.weight_scale = float(weight_scale)

        self._cached: dict[str, tuple[Any, Any]] = {}

        self._probs_chunks: list[torch.Tensor] = []
        self._target_chunks: list[torch.Tensor] = []
        self._weight_chunks: list[torch.Tensor] = []

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1).cpu()
        target = view.y.detach().cpu().long()
        weights = view.w.detach().cpu().to(torch.float32)

        self._probs_chunks.append(probs)
        self._target_chunks.append(target)
        self._weight_chunks.append(weights)

    def compute(self) -> dict[str, torch.Tensor]:
        if not self._probs_chunks:
            return {}

        y_pred = torch.cat(self._probs_chunks, dim=0).numpy()
        y_true = torch.cat(self._target_chunks, dim=0).numpy()
        weights = torch.cat(self._weight_chunks, dim=0).numpy() * self.weight_scale

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for group_name, idx in self.signal_groups.items():
            sig_idx = idx["signal"]
            bkg_idx = idx["background"]

            scores = compute_signal_score(y_pred, sig_idx, bkg_idx)
            is_signal = np.isin(y_true, sig_idx)

            scan = scan_significance(scores, weights, is_signal)
            binned = binned_significance(scores, weights, is_signal, n_bins=self.n_bins)

            out[f"max_{group_name}"] = torch.tensor(float(scan.max_significance))
            out[f"integrated_{group_name}"] = torch.tensor(float(binned.integrated_significance))

            self._cached[group_name] = (scan, binned)

        return out

    def reset(self) -> None:
        self._probs_chunks.clear()
        self._target_chunks.clear()
        self._weight_chunks.clear()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for group_name, (scan, binned) in self._cached.items():
            plot_significance_summary(
                scan.thresholds,
                scan.significances,
                scan.max_significance,
                scan.optimal_threshold,
                binned.integrated_significance,
                binned.bin_centers,
                binned.bin_significances,
                group_name,
                save_dir,
                postfix,
            )


@register_tracker
class PerSourceSignificanceTrackerTask(TrackerTask):
    """Asimov significance scan and binned `Z`, computed and plotted per source name.

    Same configuration as [`SignificanceTrackerTask`][seesawml.monitoring.tracker_tasks.SignificanceTrackerTask].
    Scalars are emitted as `max_<group>_<source>` and `integrated_<group>_<source>`.
    """

    kind = "PerSourceSignificance"

    def __init__(
        self,
        signal_groups: Mapping[str, Mapping[str, list[str]]],
        classes: Mapping[str, int] | list[str] | None = None,
        n_classes: int | None = None,
        name: str = "per_source_significance",
        plot: bool = False,
        n_bins: int = 10,
        weight_scale: float = 1.0,
    ) -> None:
        super().__init__(name=name, plot=plot)

        if not signal_groups:
            raise ValueError(f"{type(self).__name__}: `signal_groups` is required and non-empty.")

        if n_classes is not None:
            resolved_n = int(n_classes)
        elif classes is not None:
            resolved_n = len(classes)
        else:
            resolved_n = 0

        self.class_labels = _resolve_class_labels(classes, resolved_n)

        self.signal_groups: dict[str, dict[str, list[int]]] = {}
        for group_name, spec in signal_groups.items():
            sig_names = list(spec.get("signal", []))
            bkg_names = list(spec.get("background", []))
            if not sig_names or not bkg_names:
                raise ValueError(
                    f"{type(self).__name__}: signal group {group_name!r} needs both "
                    "`signal` and `background` non-empty class lists."
                )

            unknown = set(sig_names + bkg_names) - set(self.class_labels.keys())
            if unknown:
                raise ValueError(
                    f"{type(self).__name__}: signal group {group_name!r} references unknown classes "
                    f"{sorted(unknown)} (known: {sorted(self.class_labels)})."
                )

            sig_idx = [self.class_labels[c] for c in sig_names if c in self.class_labels]
            bkg_idx = [self.class_labels[c] for c in bkg_names if c in self.class_labels]
            self.signal_groups[str(group_name)] = {"signal": sig_idx, "background": bkg_idx}

        self.n_bins = int(n_bins)
        self.weight_scale = float(weight_scale)

        self._probs: dict[str, list[torch.Tensor]] = {}
        self._targets: dict[str, list[torch.Tensor]] = {}
        self._weights: dict[str, list[torch.Tensor]] = {}
        self._cached: dict[str, dict[str, tuple[Any, Any]]] = {}

    def update(self, logits: torch.Tensor, view: Any) -> None:
        probs = torch.softmax(logits.detach(), dim=-1).cpu()
        target = view.y.detach().cpu().long()
        weights = view.w.detach().cpu().to(torch.float32)

        key = view.source_name or f"source_{view.source_id}"
        self._probs.setdefault(key, []).append(probs)
        self._targets.setdefault(key, []).append(target)
        self._weights.setdefault(key, []).append(weights)

    def compute(self) -> dict[str, torch.Tensor]:
        if not self._probs:
            return {}

        out: dict[str, torch.Tensor] = {}
        self._cached.clear()

        for label, probs_chunks in self._probs.items():
            y_pred = torch.cat(probs_chunks, dim=0).numpy()
            y_true = torch.cat(self._targets[label], dim=0).numpy()
            w = torch.cat(self._weights[label], dim=0).numpy() * self.weight_scale

            per_group: dict[str, tuple[Any, Any]] = {}
            for group_name, idx in self.signal_groups.items():
                sig_idx = idx["signal"]
                bkg_idx = idx["background"]

                scores = compute_signal_score(y_pred, sig_idx, bkg_idx)
                is_signal = np.isin(y_true, sig_idx)

                scan = scan_significance(scores, w, is_signal)
                binned = binned_significance(scores, w, is_signal, n_bins=self.n_bins)

                out[f"max_{group_name}_{label}"] = torch.tensor(float(scan.max_significance))
                out[f"integrated_{group_name}_{label}"] = torch.tensor(float(binned.integrated_significance))

                per_group[group_name] = (scan, binned)

            self._cached[label] = per_group

        return out

    def reset(self) -> None:
        self._probs.clear()
        self._targets.clear()
        self._weights.clear()
        self._cached.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._cached:
            return None

        for label, per_group in self._cached.items():
            for group_name, (scan, binned) in per_group.items():
                source_postfix = f"{label}_{postfix}" if postfix else label
                plot_significance_summary(
                    scan.thresholds,
                    scan.significances,
                    scan.max_significance,
                    scan.optimal_threshold,
                    binned.integrated_significance,
                    binned.bin_centers,
                    binned.bin_significances,
                    group_name,
                    save_dir,
                    source_postfix,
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

        if n_classes is not None:
            resolved_n = int(n_classes)
        elif classes is not None:
            resolved_n = len(classes)
        else:
            resolved_n = 0

        self.class_labels = _resolve_class_labels(classes, resolved_n)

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

        self._probs_chunks: list[torch.Tensor] = []
        self._target_chunks: list[torch.Tensor] = []

    def update(self, logits: torch.Tensor, view: Any) -> None:
        if not self.plot_enabled:
            return

        probs = torch.softmax(logits.detach(), dim=-1).cpu()
        target = view.y.detach().cpu().long()
        self._probs_chunks.append(probs)
        self._target_chunks.append(target)

    def compute(self) -> dict[str, torch.Tensor]:
        return {}

    def reset(self) -> None:
        self._probs_chunks.clear()
        self._target_chunks.clear()

    def plot(self, save_dir: str, postfix: str = "") -> None:
        if not self.plot_enabled or not self._probs_chunks:
            return None

        y_pred = torch.cat(self._probs_chunks, dim=0).numpy()
        y_true = torch.cat(self._target_chunks, dim=0).numpy()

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
        return None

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
