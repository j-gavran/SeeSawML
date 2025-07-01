from typing import Any

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np

MICROSHADES_COLORS = {
    "microshades_cvd_palettes": {
        "micro_cvd_purple": ["#EFB6D6", "#E794C1", "#CC79A7", "#A1527F", "#7D3560"],
        "micro_cvd_turquoise": ["#A3E4D7", "#48C9B0", "#43BA8F", "#009E73", "#148F77"],
        "micro_cvd_blue": ["#E7F4FF", "#BCE1FF", "#7DCCFF", "#56B4E9", "#098BD9"],
        "micro_cvd_orange": ["#FFD5AF", "#FCB076", "#F09163", "#C17754", "#9D654C"],
        "micro_cvd_green": ["#DDFFA0", "#BDE6C6", "#97CE2F", "#6D9F06", "#4E7705"],
        "micro_cvd_gray": ["#F5F5F5", "#D6D6D6", "#B7B7B7", "#8B8B8B", "#616161"],
    },
    "microshades_palettes": {
        "micro_purple": ["#DADAE8", "#BCBDDC", "#9E9AC8", "#807DBA", "#6A51A3"],
        "micro_blue": ["#EFF3FF", "#C6DBEF", "#9ECAE1", "#6BAED6", "#4292C6"],
        "micro_orange": ["#FEEDA0", "#FEC44F", "#FDAE6B", "#FE9929", "#FF7F00"],
        "micro_green": ["#C7E9C0", "#A1D99B", "#74C476", "#41AB5D", "#238B45"],
        "micro_brown": ["#D8C7BE", "#CAA995", "#B78560", "#9E5C00", "#7D3200"],
        "micro_gray": ["#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252"],
    },
}


def save_plot(fig: plt.Figure, save_path: str, use_format: str = "pdf", dpi: float = 300.0) -> None:
    fig.tight_layout()
    fig.savefig(save_path, format=use_format, dpi=dpi)
    plt.close(fig)


def make_subplots_grid(n_plots: int, ratio: float = 1 / 1.618) -> tuple[int, int]:
    n_cols = int(np.sqrt(n_plots / ratio))
    n_rows = int(n_plots / n_cols)

    if n_cols * n_rows < n_plots:
        n_rows += 1

    return n_rows, n_cols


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
