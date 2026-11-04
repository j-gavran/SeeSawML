from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception
from matplotlib.backends.backend_pdf import PdfPages

from seesawml.monitoring.tracker_plotting import atlas_label, save_plot

hep.style.use(hep.style.ATLAS)

_D_LABEL = r"$D = \log\,p_S / p_B$"


@handle_plot_exception
def plot_log_ratio_linearity(result: dict[str, Any], name: str, save_path: str, save_postfix: str) -> None:
    """Plot `log(S_b / B_b)` against `D_b` with the ideal line `D + c` and the fitted line."""
    fig, ax = plt.subplots(figsize=(7.0, 6.25))
    ax.errorbar(result["d"], result["log_ratio"], yerr=result["sigma"], fmt="o", color="k", markersize=4, label="MC")

    # infinite lines, so they show across the axes even for a single point
    # the fit goes below the dashed ideal line, so both show when they agree
    if result["slope"] is not None:
        fit_label = f"Fit, slope {result['slope']:.3f} $\\pm$ {result['slope_error']:.3f}"
        ax.axline((0.0, result["intercept"]), slope=result["slope"], color="tab:blue", label=fit_label)

        # the 1 sigma band of the fitted line, from the covariance of slope and intercept
        low, high = ax.get_xlim()
        x = np.linspace(low, high, 200)
        covariance = result["fit_covariance"]
        line = result["slope"] * x + result["intercept"]
        band = np.sqrt(x**2 * covariance[0, 0] + 2.0 * x * covariance[0, 1] + covariance[1, 1])
        ax.fill_between(x, line - band, line + band, color="tab:blue", alpha=0.25, linewidth=0)
        ax.set_xlim(low, high)

    ax.axline((0.0, result["c"]), slope=1.0, ls="--", color="tab:red", label="Ideal (slope 1)")

    title = f"{name}\n$\\chi^2$/ndf = {result['chi2ndf']:.2f}"
    # the classifier read without the weight head has its prior shift `L - (D + c)` fitted
    if result["shift"] is not None:
        title += f"\nFitted shift {result['shift']:.2f}"

    ax.set_xlabel(_D_LABEL)
    ax.set_ylabel(r"$\log(S_b / B_b)$")
    ax.legend(loc="lower right", title=title)
    atlas_label(ax, loc=1)

    save_plot(fig, f"{save_path}/linearity_{name}_{save_postfix}.pdf")


@handle_plot_exception
def plot_log_ratio_residuals(result: dict[str, Any], name: str, save_path: str, save_postfix: str) -> None:
    """Plot the residuals `log(S_b / B_b) - (D_b + c)` to the ideal line."""
    residual, sigma = result["residual"], result["sigma"]

    fig, ax = plt.subplots(figsize=(7.0, 6.25))
    ax.errorbar(result["d"], residual, yerr=sigma, fmt="o", color="k", markersize=4, label="MC")
    ax.axhline(0.0, ls="--", color="tab:red", label="Ideal")

    # room above the points for the ATLAS label and the legend
    low = min(float(np.min(residual - sigma)), 0.0)
    high = max(float(np.max(residual + sigma)), 0.0)
    ax.set_ylim(low - 0.1 * (high - low), high + 0.6 * (high - low))

    ax.set_xlabel(_D_LABEL)
    ax.set_ylabel(r"$\log(S_b / B_b) - (D_b + c)$")
    ax.legend(loc="upper right", title=f"{name}\n$\\chi^2$/ndf = {result['chi2ndf']:.2f}")
    atlas_label(ax, loc=1)

    save_plot(fig, f"{save_path}/linearity_residual_{name}_{save_postfix}.pdf")


@handle_plot_exception
def plot_weight_pull(
    rows: list[dict[str, Any]], name: str, save_path: str, save_postfix: str, x: str = "offset"
) -> None:
    """Plot the offset or the pull (`x`) of the learned mean weight from the MC mean weight, one row per class, with
    the other one on the right."""
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(8.0, 2.0 + 0.45 * n_rows), layout="constrained")

    # the first class on top
    y = np.arange(n_rows)[::-1]

    # the bands are (half width, color, label), the wide band first
    offset: dict[str, Any] = {
        "values": np.array([row["offset"] for row in rows]),
        # the statistical error of the MC mean
        "errors": np.array([row["offset_error"] for row in rows]),
        "bands": [(0.1, "#ffe066", r"$\pm 0.1$"), (0.02, "#8ce99a", r"$\pm 0.02$")],
        "min_limit": 0.15,
        "label": r"$\langle \bar{w} \rangle / \langle w \rangle - 1$",
        "format": "+.3f",
    }
    pull: dict[str, Any] = {
        "values": np.array([row["pull"] for row in rows]),
        # the pull is in units of its error
        "errors": np.ones(n_rows),
        "bands": [(2.0, "#ffe066", r"$\pm 2\sigma$"), (1.0, "#8ce99a", r"$\pm 1\sigma$")],
        "min_limit": 3.0,
        "label": r"$\dfrac{\langle \bar{w} \rangle - \langle w \rangle}{\sigma}$",
        "format": "+.2f",
    }
    axis, column = (offset, pull) if x == "offset" else (pull, offset)

    for zorder, (half_width, color, label) in enumerate(axis["bands"]):
        ax.axvspan(-half_width, half_width, color=color, zorder=zorder, label=label)

    ax.axvline(0.0, ls="--", color="k", lw=1.0, zorder=2)
    ax.errorbar(axis["values"], y, xerr=axis["errors"], fmt="o", color="k", zorder=3)

    limit = max(axis["min_limit"], 1.1 * float(np.max(np.abs(axis["values"]) + axis["errors"])))
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.set_xlabel(axis["label"])

    # the other quantity of each row just right of the axes, centred under its header; mathtext gives the plus and
    # the minus sign the same width, so the digits line up
    x_column = 1.08
    ax.annotate(
        column["label"],
        xy=(x_column, n_rows - 0.5),
        xycoords=("axes fraction", "data"),
        ha="center",
        va="bottom",
        fontsize=12,
    )
    for value, y_row in zip(column["values"], y):
        ax.annotate(
            f"$\\mathrm{{{format(value, column['format'])}}}$",
            xy=(x_column, y_row),
            xycoords=("axes fraction", "data"),
            ha="center",
            va="center",
            fontsize=11,
        )

    atlas_label(ax, loc=1)
    # one column below the ATLAS label, on a white box so the bands do not run through it
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=True, framealpha=1.0, edgecolor="none")

    fig.savefig(f"{save_path}/weight_{x}_{name}_{save_postfix}.pdf", bbox_inches="tight")
    plt.close(fig)


@handle_plot_exception
def plot_weight_yield(rows: list[dict[str, Any]], name: str, save_path: str, save_postfix: str) -> None:
    """Plot the error of each class yield as a share of the MC yield of all classes, one row per class, sorted by the
    size of the share."""
    # the smallest share on top, so the ATLAS label sits over the short bars
    rows = sorted(rows, key=lambda row: abs(row["yield_share"]))
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(8.0, 2.0 + 0.45 * n_rows), layout="constrained")

    # the first row on top
    y = np.arange(n_rows)[::-1]
    shares = np.array([row["yield_share"] for row in rows])

    ax.barh(y, shares, height=0.6, color="C0", zorder=2)
    ax.axvline(0.0, ls="--", color="k", lw=1.0, zorder=3)

    # the range of the bars and zero, with a margin
    low = min(0.0, float(shares.min()))
    high = max(0.0, float(shares.max()))
    margin = 0.1 * (high - low) if high > low else 0.01
    ax.set_xlim(low - margin, high + margin)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_yticks(y, [row["label"] for row in rows])
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.set_xlabel(r"$(\sum \bar{w} - \sum w) / \sum_{\mathrm{all}} w$")
    # plain tick labels, the x10^-2 offset of matplotlib runs into the axis label
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    atlas_label(ax, loc=1)

    fig.savefig(f"{save_path}/weight_yield_{name}_{save_postfix}.pdf", bbox_inches="tight")
    plt.close(fig)


@handle_plot_exception
def plot_log_ratio_reweighting(pages: list[dict[str, Any]], name: str, save_path: str, save_postfix: str) -> None:
    """One page per observable: the background and the signal reweighted by `e^-D`, with their ratio."""
    with PdfPages(f"{save_path}/reweighting_{name}_{save_postfix}.pdf") as pdf:
        for page in pages:
            edges = page["edges"]
            background, background_error = page["background"], page["background_error"]
            reweighted, reweighted_error = page["reweighted"], page["reweighted_error"]

            fig, (ax, ratio_ax) = plt.subplots(
                2, 1, figsize=(7.0, 7.0), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
            )
            hep.histplot(
                background, edges, yerr=background_error, histtype="step", color="C0", label="Background", ax=ax
            )
            hep.histplot(
                reweighted,
                edges,
                yerr=reweighted_error,
                histtype="errorbar",
                color="k",
                label=r"Signal $\times\,e^{-D}$",
                ax=ax,
            )

            positive = np.concatenate([background[background > 0.0], reweighted[reweighted > 0.0]])
            if positive.size > 0:
                ax.set_yscale("log")
                # half the decades again above the histograms, for the ATLAS label and the legend
                low, high = positive.min(), positive.max()
                ax.set_ylim(low / 2.0, high * (2.0 * high / low) ** 0.5)

            ax.set_ylabel("Weighted events")
            ax.legend(loc="upper right", title=name)
            atlas_label(ax, loc=1)

            # the reweighted signal over the background, with both relative errors
            filled = background > 0.0
            ratio = np.divide(reweighted, background, out=np.full_like(reweighted, np.nan), where=filled)
            reweighted_relative = np.divide(
                reweighted_error, reweighted, out=np.zeros_like(reweighted), where=reweighted > 0.0
            )
            background_relative = np.divide(background_error, background, out=np.zeros_like(background), where=filled)
            ratio_error = np.abs(ratio) * np.sqrt(reweighted_relative**2 + background_relative**2)

            hep.histplot(ratio, edges, yerr=ratio_error, histtype="errorbar", color="k", ax=ratio_ax)
            ratio_ax.axhline(1.0, ls="--", color="tab:red")
            ratio_ax.set_ylim(0.0, 2.0)
            ratio_ax.set_ylabel("Ratio")
            ratio_ax.set_xlabel(page["xlabel"])

            pdf.savefig(fig)
            plt.close(fig)
