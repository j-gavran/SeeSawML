from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import seaborn as sns
from f9columnar.analysis.plotting.labels import get_label
from f9columnar.utils.helpers import handle_plot_exception
from matplotlib.backends.backend_pdf import PdfPages
from plothist import get_color_palette
from sklearn.metrics import auc, roc_curve

hep.style.use(hep.style.ATLAS)


def save_plot(fig: plt.Figure, save_path: str, use_format: str = "pdf", dpi: float = 300.0) -> None:
    fig.tight_layout()
    fig.savefig(save_path, format=use_format, dpi=dpi)
    plt.close(fig)


def sequence_colors(n_colors: int) -> list[str] | list[tuple[float, float, float]]:
    # plothist sequence palettes need at least two colors (binary asks for one), slice back to `n_colors`
    return get_color_palette("coolwarm", max(n_colors, 2))[:n_colors]


def atlas_label(
    ax: plt.Axes, loc: int = 1, llabel: str = "Internal", rlabel: str = "", fontsize: int = 12, **kwargs: Any
) -> None:
    hep.atlas.label(
        loc=loc,
        llabel=llabel,
        rlabel=rlabel,
        ax=ax,
        fontsize=fontsize,
        fontname="Latin Modern sans",
        **kwargs,
    )


def multiclass_discriminant(X: np.ndarray, epsilon: float = 1e-12, clip: bool = False) -> list[np.ndarray]:
    ds = []

    for i in range(X.shape[1]):
        numerator = X[:, i]
        denominator = np.sum(X, axis=1) - X[:, i] + epsilon
        ratio = numerator / denominator

        if clip:
            ratio = np.clip(ratio, epsilon, None)
        else:
            ratio = ratio + epsilon

        d = np.log(ratio)
        ds.append(d)

    return ds


def multiclass_group_discriminant(
    X: np.ndarray, index_groups: list[list[int]], epsilon: float = 1e-12, clip: bool = False
) -> list[np.ndarray]:
    ds: list[np.ndarray] = []
    total_sum = np.sum(X, axis=1)

    for group_indices in index_groups:
        numerator = np.sum(X[:, group_indices], axis=1)
        denominator = total_sum - numerator + epsilon
        ratio = numerator / denominator

        if clip:
            ratio = np.clip(ratio, epsilon, None)
        else:
            ratio = ratio + epsilon

        ds.append(np.log(ratio))

    return ds


@handle_plot_exception
def plot_binary_roc(fpr: np.ndarray, tpr: np.ndarray, au_roc: float, save_path: str, save_postfix: str) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    ax.plot(fpr, tpr, color="C0", label="ROC curve", lw=2.5)
    ax.plot([0, 1], [0, 1], color="C1", linestyle="--", label="Random guess", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.05))
    ax.set_xlabel("False Positive Rate", fontsize=16)
    ax.set_ylabel("True Positive Rate", fontsize=16)
    ax.set_title(f"AUROC={au_roc:.6e}", fontsize=16, loc="right")
    ax.legend(loc="lower right")

    atlas_label(ax, loc=1, fontsize=16)
    save_plot(fig, f"{save_path}/roc_curve_{save_postfix}.pdf", use_format="pdf")


REJECTION_WORKING_POINTS: tuple[float, ...] = (0.3, 0.5, 0.7, 0.85)


def weighted_roc_curve(scores: np.ndarray, is_signal: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC points `(fpr, tpr)` of the cuts `score >= threshold`, every event counting with its weight.

    Events with equal scores make one point. Signed weights are allowed, the curve can then step back.
    Both classes must have a positive summed weight.
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_signal = is_signal[order]
    signal_weights = np.where(sorted_signal, weights[order], 0.0)
    background_weights = np.where(sorted_signal, 0.0, weights[order])

    # the last event of each run of equal scores closes one cut
    last_of_run = np.append(np.flatnonzero(np.diff(sorted_scores)), sorted_scores.size - 1)
    tps = np.append(0.0, np.cumsum(signal_weights)[last_of_run])
    fps = np.append(0.0, np.cumsum(background_weights)[last_of_run])
    return fps / fps[-1], tps / tps[-1]


def rejection_at_efficiency(fpr: np.ndarray, tpr: np.ndarray, target_eff: float, eps: float = 1e-6) -> float:
    """Background rejection `1 / eps_bkg` of the tightest cut that reaches the signal efficiency `target_eff`.

    `eps_bkg` is interpolated between the two points around the first crossing, so a curve that steps
    back (signed weights) still gives one answer.
    """
    reached = np.flatnonzero(tpr >= target_eff)
    if reached.size == 0:
        return 1.0 / max(float(fpr[-1]), eps)

    idx = int(reached[0])
    if idx == 0:
        return 1.0 / max(float(fpr[0]), eps)

    fraction = (target_eff - tpr[idx - 1]) / (tpr[idx] - tpr[idx - 1])
    eps_bkg = float(fpr[idx - 1] + fraction * (fpr[idx] - fpr[idx - 1]))
    return 1.0 / max(eps_bkg, eps)


def compute_rejection_working_points(
    scores: np.ndarray,
    is_signal: np.ndarray,
    weights: np.ndarray,
    working_points: tuple[float, ...] = REJECTION_WORKING_POINTS,
) -> tuple[np.ndarray, np.ndarray, dict[float, float]]:
    """ROC arrays plus background rejection at each fixed signal-efficiency WP, every event counting with its weight."""
    is_signal = is_signal.astype(bool)

    # a short eval (e.g. the sanity check) can miss a class, or sum a class to a weight <= 0
    if float(weights[is_signal].sum()) <= 0.0 or float(weights[~is_signal].sum()) <= 0.0:
        return np.array([]), np.array([]), {}

    fpr, tpr = weighted_roc_curve(scores, is_signal, weights)
    rej: dict[float, float] = {}
    for wp in working_points:
        rej[float(wp)] = rejection_at_efficiency(fpr, tpr, float(wp))

    return fpr, tpr, rej


@handle_plot_exception
def plot_binary_bkg_rej_vs_sig_eff(
    fpr: np.ndarray,
    tpr: np.ndarray,
    save_path: str,
    save_postfix: str,
    working_points: tuple[float, ...] = REJECTION_WORKING_POINTS,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    ax.plot(tpr, 1.0 / np.maximum(fpr, 1e-6), color="C0", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_xlabel(r"Signal Efficiency $\varepsilon_\mathrm{sig}$", fontsize=16)
    ax.set_ylabel(r"Background Rejection $\varepsilon_\mathrm{bkg}^{-1}$", fontsize=16)

    ax.set_yscale("log")

    # mark background rejection at each fixed signal-efficiency working point
    wp_colors = ["#0072B2", "#009E73", "#CC79A7", "#000000", "#56B4E9"]
    handles = []
    for i, eff in enumerate(working_points):
        rej = rejection_at_efficiency(fpr, tpr, eff)
        c = wp_colors[i % len(wp_colors)]
        ax.axvline(eff, color=c, ls=":", lw=1.1, alpha=0.5, zorder=1)
        sc = ax.scatter(
            [eff],
            [rej],
            color=c,
            s=30,
            zorder=5,
            label=rf"$\varepsilon_\mathrm{{sig}}={eff:g}$:  $1/\varepsilon_\mathrm{{bkg}}$ = {rej:.3g}",
        )
        handles.append(sc)

    ax.legend(handles=handles, loc="best", fontsize=11, title=r"Bkg. rejection at fixed $\varepsilon_\mathrm{sig}$")

    atlas_label(ax, loc=1, fontsize=16)
    save_plot(fig, f"{save_path}/bkg_rej_vs_sig_eff_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_binary_precision_recall(
    precision: np.ndarray, recall: np.ndarray, au_prc: float, save_path: str, save_postfix: str
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    ax.plot(recall, precision, color="C0", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.05))
    ax.set_xlabel("Recall", fontsize=16)
    ax.set_ylabel("Precision", fontsize=16)
    ax.set_title(f"AUPRC={au_prc:.6e}", fontsize=16, loc="right")

    atlas_label(ax, loc=1, fontsize=16)
    save_plot(fig, f"{save_path}/precision_recall_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_binary_confusion_matrix(
    bcm: np.ndarray, sig_label: int, bkg_label: int, save_path: str, save_postfix: str
) -> None:
    for to_perc in [True, False]:
        fig, ax = plt.subplots(figsize=(7.0, 6.25))

        if sig_label == 0:
            xticklabels = [f"Pred {sig_label}", f"Pred {bkg_label}"]
            yticklabels = [f"True {sig_label}", f"True {bkg_label}"]
        else:
            xticklabels = [f"Pred {bkg_label}", f"Pred {sig_label}"]
            yticklabels = [f"True {bkg_label}", f"True {sig_label}"]

        # 0, 0: True negatives
        # 0, 1: False positives
        # 1, 0: False negatives
        # 1, 1: True positives

        sns.heatmap(
            bcm / bcm.sum(axis=1, keepdims=True) if to_perc else bcm,
            annot=True,
            fmt=".2%" if to_perc else "d",
            cmap="Blues",
            cbar=False,
            linewidths=0.5,
            linecolor="lightgray",
            square=True,
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            annot_kws={"fontsize": 14, "weight": "bold"},
        )

        ax.set_xlabel("Predicted Label", fontsize=16)
        ax.set_ylabel("True Label", fontsize=16)
        ax.set_title(f"Signal={sig_label}, Background={bkg_label}", fontsize=16, loc="right")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0, ha="right")

        ax.minorticks_off()
        ax.tick_params(axis="both", which="major", length=3, width=1)

        atlas_label(ax, loc=0, fontsize=16)
        if to_perc:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}_perc.pdf", use_format="pdf")
        else:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_binary_model_score(
    score: np.ndarray,
    labels: np.ndarray,
    sig_label: int,
    bkg_label: int,
    n_bins: int,
    save_path: str,
    save_postfix: str,
    density: bool = False,
    mc_weights: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    sig_weights = None if mc_weights is None else mc_weights[labels == sig_label]
    bkg_weights = None if mc_weights is None else mc_weights[labels == bkg_label]

    score_sig = score[labels == sig_label]
    score_bkg = score[labels == bkg_label]

    if "sigmoid" not in save_postfix:
        x_min = min(np.min(score_sig), np.min(score_bkg))
        x_max = max(np.max(score_sig), np.max(score_bkg))
    else:
        x_min, x_max = 0.0, 1.0

    bins = list(np.linspace(x_min, x_max, n_bins))

    ax.hist(
        score_sig,
        bins=bins,
        histtype="step",
        color="C0",
        label="Signal",
        lw=2,
        density=density,
        weights=sig_weights,
    )
    ax.hist(
        score_bkg,
        bins=bins,
        histtype="step",
        color="C1",
        label="Background",
        lw=2,
        density=density,
        weights=bkg_weights,
    )

    # ax.set_ylim(bottom=1.0)
    ax.set_yscale("log")

    ax.set_xlabel("Model Score", fontsize=16)

    ylabel = ""
    if mc_weights is not None:
        ylabel += "MC Weighted "

    if density:
        ylabel += "Normalised "

    ylabel += "Events"

    ax.set_ylabel(ylabel, fontsize=16)
    ax.legend(loc="upper right")

    atlas_label(ax, loc=1, fontsize=16)
    save_plot(fig, f"{save_path}/model_score_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_multiclass_confusion_matrix(
    cm: np.ndarray,
    labels: dict[str, int],
    save_path: str,
    save_postfix: str,
    is_weighted: bool = False,
) -> None:
    labels_lst = list(labels.keys())

    for i, label in enumerate(labels_lst):
        labels_lst[i] = get_label(label).latex_name

    for to_perc in [True, False]:
        n_labels = len(labels_lst)
        # Keep a reasonable minimum canvas so tick labels and ATLAS tag do not
        # squeeze the heatmap for small class counts.
        fig_size = max(n_labels * 0.9, 6.0)
        fig, ax = plt.subplots(figsize=(fig_size, fig_size))

        if to_perc:
            row_sums = cm.sum(axis=1, keepdims=True)
            with np.errstate(invalid="ignore"):
                cm_perc = np.where(row_sums == 0, 0.0, cm / row_sums)

        sns.heatmap(
            cm_perc if to_perc else cm,
            annot=True,
            fmt=".2%" if to_perc else (".2g" if is_weighted else "d"),
            cmap="Blues",
            cbar=False,
            linewidths=0.5,
            linecolor="lightgray",
            square=True,
            xticklabels=labels_lst,
            yticklabels=labels_lst,
            annot_kws={"fontsize": 10, "weight": "bold"},
        )

        ax.set_xlabel("Predicted Label", fontsize=16)
        ax.set_ylabel("True Label", fontsize=16)

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0, ha="right")

        plt.xlabel("Predicted")
        plt.ylabel("True")

        ax.minorticks_off()
        ax.tick_params(axis="both", which="major", length=3, width=1)

        atlas_label(ax, loc=0, fontsize=16)
        if to_perc:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}_perc.pdf", use_format="pdf")
        else:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_multiclass_model_score(
    scores: np.ndarray,
    labels: dict[str, int] | None,
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
    is_softmax: bool = True,
) -> None:
    if labels is None:
        raise ValueError("Labels dictionary must be provided for multiclass model score plotting.")

    labels_lst = list(labels.keys())

    if is_softmax:
        bins = list(np.linspace(0, 1, nbins))

    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    colors = sequence_colors(len(labels_lst) - 1)

    for i, label in enumerate(labels_lst):
        label = get_label(label).latex_name

        if not is_softmax:
            score = scores[:, i]
            bins = list(np.linspace(np.min(score), np.max(score), nbins))
        else:
            score = scores[:, i]

        ax.hist(
            score,
            bins=bins,
            label=label,
            color="r" if i == 0 else colors[i - 1],
            lw=2,
            histtype="step",
            zorder=len(labels_lst) - i,
        )

    ax.set_xlabel("Model Score", fontsize=16)
    ax.set_ylabel("Events", fontsize=16)
    ax.set_yscale("log")

    ax.legend(loc="upper right", fontsize=12)

    atlas_label(ax, loc=1, fontsize=14)
    if is_softmax:
        ax.set_xlim(-0.01, 1.01)
        save_plot(fig, f"{save_path}/multiclass_score_{save_postfix}.pdf", use_format="pdf")
    else:
        save_plot(fig, f"{save_path}/multiclass_logits_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_multiclass_one_vs_rest_roc(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    class_labels: dict[str, int],
    save_path: str,
    save_postfix: str,
    weights: np.ndarray,
) -> None:
    num_classes = len(class_labels)
    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(num_classes):
        is_class = y_true.reshape(-1) == i
        if float(weights[is_class].sum()) <= 0.0 or float(weights[~is_class].sum()) <= 0.0:
            continue

        fpr[i], tpr[i] = weighted_roc_curve(y_pred[:, i], is_class, weights)
        roc_auc[i] = float(np.trapezoid(tpr[i], fpr[i]))

    inverse_class_labels = {v: k for k, v in class_labels.items()}

    colors = sequence_colors(num_classes - 1)

    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    for i in range(num_classes):
        if i not in fpr:
            continue

        label = get_label(inverse_class_labels[i]).latex_name

        c: str | tuple[float, float, float]
        if i == 0:
            c, ls = "r", "--"
        else:
            c, ls = colors[i - 1], "-"

        ax.plot(fpr[i], tpr[i], label=f"{label} (AUC = {roc_auc[i]:.4e})", c=c, ls=ls, zorder=num_classes - i)

    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title("ROC Curve (One-vs-Rest)", loc="right", fontsize=14)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=12)

    atlas_label(ax, loc=1, fontsize=14)

    save_plot(fig, f"{save_path}/multiclass_roc_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_multiclass_discriminant(
    y_pred: np.ndarray, class_labels: dict[str, int], save_path: str, save_postfix: str, nbins: int = 60
) -> None:
    ds = multiclass_discriminant(y_pred)

    labels = list(class_labels.keys())
    colors = sequence_colors(len(labels) - 1)

    fig, ax = plt.subplots(figsize=(7.0, 6.25))

    for i, label in enumerate(labels):
        label = get_label(label).latex_name

        c: str | tuple[float, float, float]
        if i == 0:
            c = "r"
        else:
            c = colors[i - 1]

        bins = list(np.linspace(min(ds[i]), max(ds[i]), nbins))

        ax.hist(
            ds[i],
            bins=bins,
            histtype="step",
            label=label,
            lw=2,
            alpha=0.7,
            color=c,
            zorder=len(labels) - i,
        )

    ax.set_xlabel("Discriminant Score", fontsize=16)
    ax.set_ylabel("Events", fontsize=16)
    ax.set_yscale("log")

    ax.legend(loc="upper right", fontsize=12)
    atlas_label(ax, loc=1, fontsize=14)
    save_plot(fig, f"{save_path}/multiclass_log_discriminant_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_multiclass_one_vs_rest_score(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    class_labels: dict[str, int],
    save_path: str,
    save_postfix: str,
    weights: np.ndarray,
    nbins: int = 100,
) -> None:
    inverse_class_labels = {v: k for k, v in class_labels.items()}
    plot_labels = [get_label(inverse_class_labels[i]).latex_name for i in range(len(class_labels))]

    bins = list(np.linspace(0, 1, nbins))

    figs = []
    for class_idx in range(len(class_labels)):
        signal_label = plot_labels[class_idx]

        class_scores = y_pred[:, class_idx]

        signal_mask = y_true == class_idx
        signal_scores = class_scores[signal_mask]

        background_mask = y_true != class_idx
        background_scores = class_scores[background_mask]

        if len(signal_scores) == 0 or len(background_scores) == 0:
            continue

        fig, ax = plt.subplots(figsize=(7.0, 6.25))

        ax.hist(
            signal_scores,
            bins=bins,
            weights=weights[signal_mask],
            histtype="step",
            label=f"Signal: {signal_label} (One-vs-Rest)",
            lw=2.0,
            color="C0",
            density=True,
        )
        ax.hist(
            background_scores,
            bins=bins,
            weights=weights[background_mask],
            histtype="step",
            label="Background: rest",
            lw=2.0,
            color="C1",
            density=True,
        )

        ax.set_xlabel(f"Model Score for {signal_label}", fontsize=16)
        ax.set_ylabel("Events (normalized)", fontsize=16)
        ax.set_yscale("log")
        ax.legend(loc="upper right", fontsize=12)
        atlas_label(ax, loc=1, fontsize=14)

        ax.set_xlim(-0.01, 1.01)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_path}/one_vs_rest_score_{save_postfix}.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


@handle_plot_exception
def plot_multiclass_discriminant_one_vs_rest(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    class_labels: dict[str, int],
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
) -> None:
    ds = multiclass_discriminant(y_pred)

    inverse_class_labels = {v: k for k, v in class_labels.items()}
    labels = [get_label(inverse_class_labels[i]).latex_name for i in range(len(class_labels))]

    figs = []
    for i, label in enumerate(labels):
        signal_label = label

        class_scores = ds[i]

        signal_mask = y_true == i
        signal_scores = class_scores[signal_mask]

        background_mask = y_true != i
        background_scores = class_scores[background_mask]

        if len(signal_scores) == 0 or len(background_scores) == 0:
            continue

        fig, ax = plt.subplots(figsize=(7.0, 6.25))

        signal_min_max = (min(signal_scores), max(signal_scores))
        background_min_max = (min(background_scores), max(background_scores))

        bins = list(
            np.linspace(
                min(signal_min_max[0], background_min_max[0]),
                max(signal_min_max[1], background_min_max[1]),
                nbins,
            )
        )

        ax.hist(
            signal_scores,
            bins=bins,
            histtype="step",
            label=f"Signal: {signal_label} (One-vs-Rest)",
            lw=2.0,
            color="C0",
        )
        ax.hist(
            background_scores,
            bins=bins,
            histtype="step",
            label="Background: rest",
            lw=2.0,
            color="C1",
        )

        ax.set_xlabel(f"Discriminant Score for {signal_label}", fontsize=16)
        ax.set_ylabel("Events", fontsize=16)
        ax.set_yscale("log")
        ax.legend(loc="upper right", fontsize=12)
        atlas_label(ax, loc=1, fontsize=14)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_path}/one_vs_rest_discriminant_{save_postfix}.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


@handle_plot_exception
def plot_grouped_multiclass_score(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    index_groups: dict[str, list[int]],
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
) -> None:
    bins = list(np.linspace(0, 1, nbins))

    figs = []
    for group_name, group_indices in index_groups.items():
        group_scores = np.sum(y_pred[:, group_indices], axis=1)

        signal_mask = np.isin(y_true, group_indices)
        signal_scores = group_scores[signal_mask]
        background_scores = group_scores[~signal_mask]

        fig, ax = plt.subplots(figsize=(7.0, 6.25))
        ax.hist(
            signal_scores,
            bins=bins,
            histtype="step",
            label=f"Signal: {group_name}",
            lw=2.0,
            color="C0",
            density=True,
        )
        ax.hist(
            background_scores,
            bins=bins,
            histtype="step",
            label="Background: rest",
            lw=2.0,
            color="C1",
            density=True,
        )

        if signal_scores.size:
            signal_min_max = (float(np.min(signal_scores)), float(np.max(signal_scores)))
        else:
            signal_min_max = (0.0, 0.0)

        ax.text(
            0.05,
            0.05,
            f"Signal: {group_name}\nMin: {signal_min_max[0]:.3f}, Max: {signal_min_max[1]:.3f}",
            transform=ax.transAxes,
            fontsize=12,
            verticalalignment="bottom",
        )

        ax.set_xlabel(f"Group Score for {group_name}", fontsize=16)
        ax.set_ylabel("Events (normalized)", fontsize=16)
        ax.set_yscale("log")
        ax.legend(loc="upper right", fontsize=12)
        atlas_label(ax, loc=1, fontsize=14)
        ax.set_xlim(-0.01, 1.01)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_path}/grouped_score_{save_postfix}.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


@handle_plot_exception
def plot_grouped_multiclass_discriminant(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    index_groups: dict[str, list[int]],
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
) -> None:
    group_names = list(index_groups.keys())
    ds = multiclass_group_discriminant(y_pred, [index_groups[g] for g in group_names])

    figs = []
    for i, group_name in enumerate(group_names):
        group_indices = index_groups[group_name]
        class_scores = ds[i]

        signal_mask = np.isin(y_true, group_indices)
        signal_scores = class_scores[signal_mask]
        background_scores = class_scores[~signal_mask]

        fig, ax = plt.subplots(figsize=(7.0, 6.25))

        if signal_scores.size and background_scores.size:
            lo = float(min(signal_scores.min(), background_scores.min()))
            hi = float(max(signal_scores.max(), background_scores.max()))
            bins = np.linspace(lo, hi, nbins)
        else:
            bins = np.linspace(-10.0, 10.0, nbins)

        ax.hist(
            signal_scores,
            bins=bins,  # type: ignore[arg-type]
            histtype="step",
            label=f"Signal: {group_name}",
            lw=2.0,
            color="C0",
        )
        ax.hist(
            background_scores,
            bins=bins,  # type: ignore[arg-type]
            histtype="step",
            label="Background: rest",
            lw=2.0,
            color="C1",
        )

        ax.set_xlabel(f"Group Discriminant for {group_name}", fontsize=16)
        ax.set_ylabel("Events", fontsize=16)
        ax.set_yscale("log")
        ax.legend(loc="upper right", fontsize=12)
        atlas_label(ax, loc=1, fontsize=14)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_path}/grouped_discriminant_{save_postfix}.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


@handle_plot_exception
def plot_group_one_vs_rest_score(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    member_idx: list[int],
    group_name: str,
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
) -> None:
    if not member_idx:
        return

    p_group = np.sum(y_pred[:, member_idx], axis=1)
    is_signal = np.isin(y_true, member_idx)

    score_sig = p_group[is_signal]
    score_bkg = p_group[~is_signal]

    bins = list(np.linspace(0, 1, nbins))

    fig, ax = plt.subplots(figsize=(7.0, 6.25))
    ax.hist(
        score_sig,
        bins=bins,
        histtype="step",
        lw=2.0,
        color="C0",
        density=True,
        label=f"Signal: {group_name}",
    )
    ax.hist(
        score_bkg,
        bins=bins,
        histtype="step",
        lw=2.0,
        color="C1",
        density=True,
        label="Background: rest",
    )

    ax.set_xlabel(f"Model Score for {group_name} (one-vs-rest)", fontsize=16)
    ax.set_ylabel("Events (normalized)", fontsize=16)
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=12)
    atlas_label(ax, loc=1, fontsize=14)

    save_plot(fig, f"{save_path}/one_vs_rest_group_score_{group_name}_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_group_one_vs_rest_roc(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    member_idx: list[int],
    group_name: str,
    save_path: str,
    save_postfix: str,
) -> None:
    if not member_idx:
        return

    p_group = np.sum(y_pred[:, member_idx], axis=1)
    is_signal = np.isin(y_true, member_idx)

    fpr, tpr, _ = roc_curve(is_signal.astype(int), p_group)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7.0, 6.25))
    ax.plot(fpr, tpr, label=f"{group_name} (AUC = {roc_auc:.4e})")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_title(f"ROC Curve (OVR: {group_name})", loc="right")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=12)
    atlas_label(ax, loc=1, fontsize=14)

    save_plot(fig, f"{save_path}/one_vs_rest_group_roc_{group_name}_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_group_one_vs_rest_discriminant(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    member_idx: list[int],
    group_name: str,
    save_path: str,
    save_postfix: str,
    nbins: int = 100,
    epsilon: float = 1e-12,
) -> None:
    if not member_idx:
        return

    p_group = np.sum(y_pred[:, member_idx], axis=1)
    p_rest = 1.0 - p_group
    disc = np.log((p_group + epsilon) / (p_rest + epsilon))

    is_signal = np.isin(y_true, member_idx)
    signal_scores = disc[is_signal]
    background_scores = disc[~is_signal]

    if signal_scores.size and background_scores.size:
        lo = float(min(signal_scores.min(), background_scores.min()))
        hi = float(max(signal_scores.max(), background_scores.max()))
        bins = np.linspace(lo, hi, nbins)
    else:
        bins = np.linspace(-10.0, 10.0, nbins)

    fig, ax = plt.subplots(figsize=(7.0, 6.25))
    ax.hist(signal_scores, bins=bins, histtype="step", lw=2.0, color="C0", label=f"Signal: {group_name}")  # type: ignore[arg-type]
    ax.hist(background_scores, bins=bins, histtype="step", lw=2.0, color="C1", label="Background: rest")  # type: ignore[arg-type]

    ax.set_xlabel(f"Discriminant for {group_name} (log p_group/p_rest)", fontsize=16)
    ax.set_ylabel("Events", fontsize=16)
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=12)
    atlas_label(ax, loc=1, fontsize=14)

    save_plot(
        fig,
        f"{save_path}/one_vs_rest_group_discriminant_{group_name}_{save_postfix}.pdf",
        use_format="pdf",
    )


@handle_plot_exception
def plot_significance_summary(
    integrated_significance: float,
    bin_edges: np.ndarray,
    bin_significances: np.ndarray,
    name: str,
    save_path: str,
    save_postfix: str,
) -> None:
    """Plot the per-bin and integrated binned Asimov significance.

    Per-bin Z is drawn against the BIN INDEX, one equal-width slot per bin, with the
    score edges as tick labels. The bins come from an equal-population quantile grid
    (plus minimum-statistics merging), so on a linear score axis nearly all of them
    would collapse into an invisible sliver wherever the score distribution
    concentrates -- e.g. near zero for a physical posterior.
    """
    mu_upper_int = 1.645 / integrated_significance if integrated_significance > 0 else float("inf")
    has_positive = bool(np.any(bin_significances > 0.0)) or integrated_significance > 0.0

    n_bins = len(bin_significances)
    index_edges = np.arange(n_bins + 1, dtype=float)
    # label a handful of slot boundaries with their score values
    n_ticks = min(9, n_bins + 1)
    tick_pos = np.unique(np.linspace(0, n_bins, n_ticks).round().astype(int))
    tick_labels = [f"{bin_edges[i]:.3g}" for i in tick_pos]

    def _draw(ax: plt.Axes, log_y: bool) -> None:
        ax.stairs(
            bin_significances,
            index_edges,
            color="C0",
            lw=2.0,
            baseline=None if (log_y and has_positive) else 0.0,
            label="Per-bin Z",
        )
        ax.axhline(
            integrated_significance, color="C3", ls="-", lw=2.5, label=f"Integrated Z = {integrated_significance:.3f}"
        )
        ax.text(
            0.95,
            0.05,
            f"Expected (approx.) 95% CL: $\\mu$ < {mu_upper_int:.2f}",
            transform=ax.transAxes,
            fontsize=11,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.8),
        )
        ax.set_xlim(0, n_bins)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=10)
        ax.set_xlabel("Signal Score (equal-population bins)", fontsize=14)
        ax.set_ylabel("Significance (Asimov)", fontsize=14)

        if log_y and has_positive:
            ax.set_yscale("log")
            ax.set_title(f"Binned Significance (log $y$): {name}", fontsize=14, loc="right")
        else:
            ax.set_ylim(bottom=0.0)
            ax.set_title(f"Binned Significance: {name}", fontsize=14, loc="right")

        ax.legend(loc="best", fontsize=11)
        atlas_label(ax, loc=1, fontsize=14)

    out_path = f"{save_path}/significance_summary_{name}_{save_postfix}.pdf"
    with PdfPages(out_path) as pdf:
        for log_y in (False, True):
            fig, ax = plt.subplots(figsize=(7.0, 6.25))
            _draw(ax, log_y)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


def _moe_expert_panel(
    pdf: PdfPages, values: np.ndarray, expected: float, color: str, panel_title: str, suptitle: str
) -> None:
    """Draw the token fraction of each expert as one bar chart on a new page of `pdf`."""
    expert_idx = np.arange(len(values))

    fig, ax = plt.subplots(1, 1, figsize=(5.5, 4.5))
    ax.bar(expert_idx, values, color=color, edgecolor="black")
    ax.axhline(expected, color="red", ls="--", lw=1.5, label=f"uniform={expected:.3f}")
    ax.set_title(panel_title, fontsize=15, loc="left")
    ax.set_ylabel("Token fraction", fontsize=14)
    ax.set_xlabel("# Expert", fontsize=14)
    ax.set_xticks(expert_idx)
    ax.set_xlim(-0.5, len(values) - 0.5)
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.legend(loc="upper right", fontsize=11)
    fig.suptitle(suptitle, fontsize=15)
    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


@handle_plot_exception
def plot_moe_expert_token_fraction_histogram(
    layers: list[dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    """Multi-page PDF of per-expert token-fraction histograms.

    `layers` is a list of dicts, one per MoE layer:
        {
            "layer_index": int,
            "util_global": np.ndarray of shape (n_experts,),
            "util_per_source_per_modality":
                np.ndarray of shape (n_sources, n_modalities, n_experts),
            "sm_token_counts":
                np.ndarray of shape (n_sources, n_modalities),
            "expected": float,                    # uniform-routing reference
            "source_keys": list[str] | None,
            "modality_keys": list[str] | None,
        }
    """
    if not layers:
        return None

    with PdfPages(f"{save_path}/moe_expert_histograms_{save_postfix}.pdf") as pdf:
        for layer in layers:
            layer_index: int = int(layer["layer_index"])
            util_global: np.ndarray = layer["util_global"]
            util_per_sm: np.ndarray = layer["util_per_source_per_modality"]
            sm_counts: np.ndarray = layer["sm_token_counts"]
            expected: float = float(layer["expected"])
            source_keys: list[str] | None = layer.get("source_keys")
            modality_keys: list[str] | None = layer.get("modality_keys")

            n_experts = util_global.shape[0]

            n_sources, n_modalities, _ = util_per_sm.shape

            # global panel: per-expert utilization across all sources x modalities
            # (and CLS / register tokens), straight from `_expert_util_buffer`.
            _moe_expert_panel(
                pdf,
                util_global,
                expected,
                color="C0",
                panel_title="Global (all sources, all modalities)",
                suptitle=f"MoE layer {layer_index} - global",
            )

            for m in range(n_modalities):
                modality_label = (
                    modality_keys[m] if (modality_keys is not None and m < len(modality_keys)) else f"modality_{m}"
                )

                # token-weighted modality-global: weighted average of source rows by per-(s, m) token counts
                weights = sm_counts[:, m].astype(np.float64)  # (n_sources,)
                weight_sum = float(weights.sum())
                if weight_sum > 0.0:
                    modality_global = (weights[:, None] * util_per_sm[:, m, :]).sum(axis=0) / weight_sum
                else:
                    modality_global = np.zeros(n_experts, dtype=util_per_sm.dtype)

                _moe_expert_panel(
                    pdf,
                    modality_global,
                    expected,
                    color="C0",
                    panel_title=f"Modality {modality_label} (all sources)",
                    suptitle=f"MoE layer {layer_index} - modality {modality_label}",
                )

                # skip sources that never emitted this modality (their row is identically zero)
                source_indices = [s for s in range(n_sources) if weights[s] > 0.0]
                for panel_i, s in enumerate(source_indices):
                    src_label = source_keys[s] if (source_keys is not None and s < len(source_keys)) else f"source_{s}"
                    _moe_expert_panel(
                        pdf,
                        util_per_sm[s, m],
                        expected,
                        color=f"C{(panel_i + 1) % 10}",
                        panel_title=rf"Source {src_label} $\times$ modality {modality_label}",
                        suptitle=f"MoE layer {layer_index} - modality {modality_label} - source {src_label}",
                    )
