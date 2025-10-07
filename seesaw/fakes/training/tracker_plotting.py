import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception
from matplotlib.backends.backend_pdf import PdfPages
from plothist import plot_hist
from uncertainties import unumpy as unp

from seesaw.utils.features import get_feature
from seesaw.utils.plots_utils import atlas_label, get_color, save_plot


@handle_plot_exception
def plot_num_den_weights(
    weights_hists: dict[str, hist.Hist], save_dir: str, save_prefix: str, atlas_marker: str = "Internal"
) -> None:
    labels = {
        "data_prescales": "Data",
        "data_out": "NN data output",
        "data_density": "NN data density",
        "data_sub": "Data - MC for data",
        "data_reweighted": "Data reweighted",
        "mc_weights": "MC",
        "mc_out": "NN MC output",
        "mc_density": "NN MC density",
        "mc_sub": "Data - MC for MC",
        "mc_reweighted": "MC reweighted",
    }

    c = get_color("Blue").rgb

    figs = []
    for k, label in labels.items():
        fig, ax = plt.subplots(figsize=(7, 5.8))

        h = weights_hists[k]
        plot_hist(h, ax=ax, histtype="step", lw=2, color=c)

        label = labels[k]

        ax.set_xlabel(f"{label} weights")
        ax.set_ylabel("Events")
        ax.set_yscale("log")

        ax.set_ylim(1, None)

        if atlas_marker is not None:
            atlas_label(ax, loc=0, llabel=atlas_marker)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_dir}/{save_prefix}weights.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


@handle_plot_exception
def plot_num_den_hists(
    hists: dict[str, dict[str, hist.Hist]], save_dir: str, save_prefix: str, atlas_marker: str = "Internal"
) -> None:
    _colors = ["GreenDarker", "Black", "RedDarker", "BlueDarker"]
    colors = [get_color(c).rgb for c in _colors]

    figs = []

    for k, h_dct in hists.items():
        data_h, mc_h = h_dct["data"], h_dct["mc"]
        data_reweighted_h, mc_reweighted_h = h_dct["data_reweighted"], h_dct["mc_reweighted"]

        mc_h_unp = unp.uarray(mc_h.values(), np.sqrt(mc_h.variances()))  # type: ignore
        data_h_unp = unp.uarray(data_h.values(), np.sqrt(data_h.variances()))  # type: ignore
        sub_h_unp = data_h_unp - mc_h_unp

        nbins = len(mc_h.axes[0].edges) - 1
        markersize = max(4, 32 / np.sqrt(nbins))

        for p in range(2):
            fig, ax = plt.subplots(figsize=(7, 5.8))

            ax.errorbar(
                x=mc_h.axes[0].centers,
                y=unp.nominal_values(sub_h_unp),
                yerr=unp.std_devs(sub_h_unp),
                fmt="o",
                color=colors[0],
                linestyle="None",
                markersize=markersize,
                linewidth=1,
                label="Data - MC",
            )

            if p == 0:
                hep.histplot(
                    [mc_h, data_reweighted_h, data_h],
                    ax=ax,
                    stack=False,
                    histtype="errorbar",
                    color=[colors[2], colors[3], colors[1]],
                    label=["MC", "NN data reweighted", "Data"],
                    marker="o",
                    markersize=markersize,
                )
            else:
                hep.histplot(
                    [mc_h, mc_reweighted_h, data_h],
                    ax=ax,
                    stack=False,
                    histtype="errorbar",
                    color=[colors[2], colors[3], colors[1]],
                    label=["MC", "NN MC reweighted", "Data"],
                    marker="o",
                    markersize=markersize,
                )

            ax.set_xlabel(str(get_feature(k)))
            ax.set_ylabel("Events")

            if getattr(data_h, "logx", False):
                ax.set_xscale("log")

            ax.set_yscale("log")
            ax.set_xlim(mc_h.axes[0].edges[0], mc_h.axes[0].edges[-1])
            ax.legend()

            if atlas_marker is not None:
                atlas_label(ax, loc=0, llabel=atlas_marker)

            figs.append(fig)
            plt.close(fig)

    with PdfPages(f"{save_dir}/{save_prefix}nn_reweighted.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")


def plot_ratio_distributions(
    hists: dict[str, hist.Hist], save_dir: str, save_prefix: str, atlas_marker: str = "Internal"
) -> None:
    figs = []

    for k, h in hists.items():
        fig, ax = plt.subplots(figsize=(7, 5.8))

        plot_hist(h, ax=ax, histtype="step", lw=2)

        ax.set_xlabel(k.capitalize())
        ax.set_ylabel("Events")
        ax.set_yscale("log")

        ax.set_ylim(1, None)

        if atlas_marker is not None:
            atlas_label(ax, loc=0, llabel=atlas_marker)

        figs.append(fig)
        plt.close(fig)

    with PdfPages(f"{save_dir}/{save_prefix}density_ratio.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")
