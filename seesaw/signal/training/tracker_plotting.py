import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import seaborn as sns
from f9columnar.utils.helpers import handle_plot_exception

from seesaw.utils.plots_utils import atlas_label, save_plot


@handle_plot_exception
def plot_binary_roc(fpr: np.ndarray, tpr: np.ndarray, au_roc: float, save_path: str, save_postfix: str) -> None:
    plt.style.use(hep.style.ATLAS)
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(fpr, tpr, color="C0", label="ROC curve", lw=2.5)
    ax.plot([0, 1], [0, 1], color="C1", linestyle="--", label="Random guess", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.05))
    ax.set_xlabel("False Positive Rate", fontsize=16)
    ax.set_ylabel("True Positive Rate", fontsize=16)
    ax.set_title(f"AUROC={au_roc:.6e}", fontsize=16, loc="right")
    ax.legend(loc="lower right")

    atlas_label(ax, loc=0, fontsize=16)
    save_plot(fig, f"{save_path}/roc_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_bkg_rej_vs_sig_eff(fpr: np.ndarray, tpr: np.ndarray, save_path: str, save_postfix: str) -> None:
    plt.style.use(hep.style.ATLAS)
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(tpr, 1 / (fpr + 1e-6), color="C0", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_xlabel(r"Signal Efficiency $\varepsilon_\mathrm{sig}$", fontsize=16)
    ax.set_ylabel(r"Background Rejection $\varepsilon_\mathrm{bkg}^{-1}$", fontsize=16)

    ax.set_yscale("log")

    atlas_label(ax, loc=0, fontsize=16)
    save_plot(fig, f"{save_path}/bkg_rej_vs_sig_eff_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_binary_precision_recall(
    precision: np.ndarray, recall: np.ndarray, au_prc: float, save_path: str, save_postfix: str
) -> None:
    plt.style.use(hep.style.ATLAS)
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.plot(recall, precision, color="C0", lw=2.5)
    ax.set_xlim((0.0, 1.0))
    ax.set_ylim((0.0, 1.05))
    ax.set_xlabel("Recall", fontsize=16)
    ax.set_ylabel("Precision", fontsize=16)
    ax.set_title(f"AUPRC={au_prc:.6e}", fontsize=16, loc="right")

    atlas_label(ax, loc=0, fontsize=16)
    save_plot(fig, f"{save_path}/precision_recall_curve_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_binary_confusion_matrix(
    bcm: np.ndarray, sig_label: int, bkg_label: int, save_path: str, save_postfix: str
) -> None:
    plt.style.use(hep.style.ATLAS)

    for to_perc in [True, False]:
        fig, ax = plt.subplots(figsize=(8, 7))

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
            bcm / bcm.sum() * 100 if to_perc else bcm,
            annot=True,
            fmt=".3f" if to_perc else "d",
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
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, ha="right")

        atlas_label(ax, loc=0, fontsize=16)
        if to_perc:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}_perc.pdf", use_format="pdf")
        else:
            save_plot(fig, f"{save_path}/confusion_matrix_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_model_score(
    score: np.ndarray,
    labels: np.ndarray,
    sig_label: int,
    bkg_label: int,
    x_min: float,
    x_max: float,
    n_bins: int,
    save_path: str,
    save_postfix: str,
    density: bool = False,
    mc_weights: np.ndarray | None = None,
) -> None:
    plt.style.use(hep.style.ATLAS)
    fig, ax = plt.subplots(figsize=(8, 7))

    bins = list(np.linspace(x_min, x_max, n_bins))

    sig_weights = None if mc_weights is None else mc_weights[labels == sig_label]
    bkg_weights = None if mc_weights is None else mc_weights[labels == bkg_label]

    ax.hist(
        score[labels == sig_label],
        bins=bins,
        histtype="step",
        color="C0",
        label="Signal",
        lw=2,
        density=density,
        weights=sig_weights,
    )
    ax.hist(
        score[labels == bkg_label],
        bins=bins,
        histtype="step",
        color="C1",
        label="Background",
        lw=2,
        density=density,
        weights=bkg_weights,
    )

    ax.set_ylim(bottom=1.0)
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

    atlas_label(ax, loc=0, fontsize=16)
    save_plot(fig, f"{save_path}/model_score_{save_postfix}.pdf", use_format="pdf")
