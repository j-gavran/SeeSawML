from typing import Any

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import set_default_font_family

set_default_font_family()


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
