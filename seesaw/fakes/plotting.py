from typing import Any

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception, set_default_font_family
from plothist import plot_hist
from uncertainties import unumpy as unp

plt.style.use(hep.style.ATLAS)
set_default_font_family()


def save_plot(fig: plt.Figure, save_path: str, use_format: str = "pdf", dpi: float = 300.0) -> None:
    fig.tight_layout()
    fig.savefig(save_path, format=use_format, dpi=dpi)
    plt.close(fig)


def atlas_label(
    ax: plt.Axes, loc: int = 0, llabel: str = "Internal", rlabel: str = "", fontsize: int = 12, **kwargs: Any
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


@handle_plot_exception
def plot_num_den_weights(weights_hists: dict[str, hist.Hist], save_dir: str, save_prefix: str):
    fig, axs = plt.subplots(2, 3, figsize=(20, 12))
    axs = axs.flatten()

    labels = {
        "data": "Data",
        "mc": "MC",
        "data_nn": "NN data",
        "mc_nn": "NN MC",
        "data_reweighted": "Data reweighted",
        "mc_reweighted": "MC reweighted",
    }

    for i, (k, h) in enumerate(weights_hists.items()):
        ax, label = axs[i], labels[k]
        plot_hist(h, ax=ax, label=label, histtype="step", lw=2, color=f"C{i}")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.set_yscale("log")
        ax.legend()

    atlas_label(axs[0], loc=0)

    save_str = f"{save_dir}/{save_prefix}weights"
    save_plot(fig, f"{save_str}.png", use_format="png", dpi=100)


def plot_num_den_hists(hists: dict[str, dict[str, hist.Hist]], save_dir: str, save_prefix: str) -> None:
    for k, h_dct in hists.items():
        data_h, mc_h = h_dct["data"], h_dct["mc"]
        data_reweighted_h, mc_reweighted_h = h_dct["data_reweighted"], h_dct["mc_reweighted"]

        mc_h_unp = unp.uarray(mc_h.values(), np.sqrt(mc_h.variances()))  # type: ignore
        data_h_unp = unp.uarray(data_h.values(), np.sqrt(data_h.variances()))  # type: ignore
        sub_h_unp = data_h_unp - mc_h_unp

        fig, axs = plt.subplots(1, 2, figsize=(16, 7))
        axs = axs.flatten()

        for ax in axs:
            ax.errorbar(
                x=mc_h.axes[0].centers,
                y=unp.nominal_values(sub_h_unp),
                yerr=unp.std_devs(sub_h_unp),
                fmt="o",
                color="green",
                linestyle="None",
                markersize=1,
                linewidth=1,
                label="Data - MC",
            )

        hep.histplot(
            [data_h, mc_h, data_reweighted_h],
            ax=axs[0],
            stack=False,
            histtype="errorbar",
            color=["black", "blue", "red"],
            label=["Data", "MC", "NN data reweighted"],
            marker="o",
            markersize=1,
        )

        hep.histplot(
            [data_h, mc_h, mc_reweighted_h],
            ax=axs[1],
            stack=False,
            histtype="errorbar",
            color=["black", "blue", "red"],
            label=["Data", "MC", "NN MC reweighted"],
            marker="o",
            markersize=1,
        )

        for ax in axs:
            ax.set_xlabel("Variable [GeV]")
            ax.set_ylabel("Events")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend()

        atlas_label(axs[0], loc=0)

        save_str = f"{save_dir}/{save_prefix}{k}_nn_reweighted"
        save_plot(fig, f"{save_str}.png", use_format="png", dpi=300)
