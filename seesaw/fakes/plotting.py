from typing import Any

import hist
import matplotlib.pyplot as plt
import mplhep as hep
from f9columnar.utils.helpers import handle_plot_exception, set_default_font_family
from plothist import plot_hist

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
        "nn_data": "NN data",
        "nn_mc": "NN MC",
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

    save_str = f"{save_dir}/{save_prefix}num_den_weights"
    save_plot(fig, f"{save_str}.png", use_format="png")
