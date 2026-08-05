import matplotlib

matplotlib.use("Agg")

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from f9columnar.analysis.plotting.labels import get_label
from f9columnar.utils.helpers import handle_plot_exception
from matplotlib.backends.backend_pdf import PdfPages
from plothist import get_color_palette

from seesawml.monitoring.tracker_plotting import atlas_label, save_plot


@handle_plot_exception
def plot_binned_predicted_weight(
    classes: dict[str, dict[str, Any]],
    bin_edges: np.ndarray,
    save_path: str,
    save_postfix: str,
) -> None:
    """Binned conditional-mean closure of the standardized realized-class prediction.

    Receives only the reduced per-class histograms and sufficient statistics,
    so plotting has the same bounded memory use as scalar-only monitoring.
    """
    if not classes:
        return None

    edges = np.asarray(bin_edges, dtype=float)
    colors = get_color_palette("cubehelix", max(len(classes), 2))

    with PdfPages(f"{save_path}/predicted_weight_{save_postfix}.pdf") as pdf:
        # Binned conditional-mean closure.  The bins are formed from the
        # prediction and the y=x diagonal is therefore the pass/fail reference.
        fig, ax = plt.subplots(figsize=(7.0, 6.25))
        lo, hi = float(edges[0]), float(edges[-1])
        ax.plot([lo, hi], [lo, hi], color="grey", ls="--", lw=1.5, label="perfect closure")
        for color, (name, d) in zip(colors, classes.items()):
            count = np.asarray(d["pred_hist"], dtype=float)
            occupied = count > 0
            if not bool(occupied.any()):
                continue
            diagnostic = f"{get_label(name).latex_name}  (spread={float(d['pred_spread']):.2g}, R²={float(d['r2']):.2f}"
            if d.get("modeled_variance") is not None:
                diagnostic += f", Var={float(d['modeled_variance']):.2g}"
            diagnostic += ")"
            ax.errorbar(
                np.asarray(d["mean_pred_bin"], dtype=float)[occupied],
                np.asarray(d["mean_target_bin"], dtype=float)[occupied],
                yerr=np.asarray(d["target_se_bin"], dtype=float)[occupied],
                fmt="o",
                ms=4.5,
                lw=1.0,
                capsize=2,
                color=color,
                label=diagnostic,
            )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"mean predicted $\langle\bar w/Z\rangle$", fontsize=13)
        ax.set_ylabel(r"mean observed $\langle w/Z\rangle$", fontsize=13)
        ax.legend(loc="best", fontsize=8)
        atlas_label(ax, loc=0, fontsize=14)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


@handle_plot_exception
def plot_weight_head_closure_summary_stats(
    classes: dict[str, dict[str, Any]],
    save_path: str,
    save_postfix: str,
) -> None:
    """Closure summary drawn directly from reduced sufficient statistics."""
    classes = {name: d for name, d in classes.items() if d.get("ratio") is not None}
    if not classes:
        return None

    names = list(classes)
    ratio = np.asarray([float(classes[n]["ratio"]) for n in names])
    rel_se = np.asarray([float(classes[n]["rel_se"]) for n in names])
    pull = np.asarray([float(classes[n]["pull"]) for n in names])
    flagged = np.asarray([bool(classes[n]["unreliable"]) for n in names])
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(max(8.0, 0.7 * len(names) + 3.0), 5.5))
    ax.axhline(1.0, color="grey", ls="--", lw=1.2, zorder=1, label="perfect closure")
    ax.errorbar(
        x,
        np.ones_like(ratio),
        yerr=rel_se,
        fmt="o",
        color="black",
        ms=6,
        capsize=3,
        zorder=4,
        label=r"$\pm 1\sigma_\mathrm{stat}$ on $\langle\bar w-w\rangle_k$",
    )
    sc = ax.scatter(
        x,
        ratio,
        c=pull,
        cmap="coolwarm",
        vmin=-5.0,
        vmax=5.0,
        s=90,
        marker="s",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
        label=r"$\langle\bar w\rangle_k/\langle w\rangle_k$",
    )
    if bool(flagged.any()):
        ax.scatter(
            x[flagged],
            ratio[flagged],
            s=210,
            facecolors="none",
            edgecolors="0.4",
            linewidth=1.3,
            zorder=2,
            label=r"$\langle w\rangle_k$ compatible with 0",
        )

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(r"paired closure pull", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([get_label(n).latex_name for n in names], rotation=45, ha="right", fontsize=9)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylabel("predicted / true mean weight", fontsize=13)
    ax.set_title("weight-head closure summary", fontsize=12, loc="right")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", ls=":", alpha=0.4)
    atlas_label(ax, loc=0, fontsize=12)
    save_plot(fig, f"{save_path}/weight_head_closure_summary_{save_postfix}.pdf", use_format="pdf")


@handle_plot_exception
def plot_mdn_binned_diagnostics(
    classes: dict[str, dict[str, Any]],
    pit_edges: np.ndarray,
    density_edges: np.ndarray,
    save_path: str,
    save_postfix: str,
) -> None:
    """PIT and posterior-predictive MDN pages from fixed histograms/grids."""
    if not classes:
        return None

    pit_edges = np.asarray(pit_edges, dtype=float)
    density_edges = np.asarray(density_edges, dtype=float)
    density_centers = 0.5 * (density_edges[:-1] + density_edges[1:])

    with PdfPages(f"{save_path}/mdn_mixture_{save_postfix}.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(7.0, 6.25))
        total = np.sum([np.asarray(d["pit_hist"], dtype=float) for d in classes.values()], axis=0)
        n = float(total.sum())
        density = total / n * total.size if n > 0.0 else total
        ax.stairs(density, pit_edges, color="C0", lw=2.0)
        ax.axhline(1.0, color="grey", ls="--", lw=1.5, label="uniform (calibrated)")
        ax.set_xlabel("PIT", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.legend(loc="best", fontsize=11)
        atlas_label(ax, loc=0, fontsize=14)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        for name, d in classes.items():
            count = float(d["count"])
            if count <= 0.0:
                continue
            true_hist = np.asarray(d["target_t_hist"], dtype=float)
            true_width_density = true_hist / max(float(true_hist.sum()), 1.0) / np.diff(density_edges)
            predicted_density = np.asarray(d["predicted_density"], dtype=float) / count

            fig, ax = plt.subplots(figsize=(7.0, 6.25))
            ax.stairs(
                true_width_density,
                density_edges,
                color="C1",
                lw=2.0,
                ls="--",
                label="true transformed weight",
            )
            ax.plot(
                density_centers,
                predicted_density,
                color="C0",
                lw=2.0,
                label="predicted mixture (event average)",
            )
            ax.set_xlabel(r"$t=\operatorname{asinh}(w/\lambda_{sk})$", fontsize=14)
            ax.set_ylabel("Density", fontsize=14)
            ax.set_yscale("log")
            ax.set_ylim(bottom=1.0e-5)
            ax.set_title(
                f"{get_label(name).latex_name}  PIT $\\chi^2_\\nu={float(d['pit_chi2']):.2f}$",
                fontsize=12,
                loc="right",
            )
            ax.legend(loc="best", fontsize=10)
            atlas_label(ax, loc=0, fontsize=14)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
