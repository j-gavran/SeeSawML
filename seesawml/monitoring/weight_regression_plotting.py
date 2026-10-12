from typing import Any

import matplotlib

matplotlib.use("Agg")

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
