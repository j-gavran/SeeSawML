import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception, set_default_font_family
from matplotlib.backends.backend_pdf import PdfPages
from plothist import get_color_palette, plot_hist
from uncertainties import unumpy as unp

from seesaw.utils.features import get_feature
from seesaw.utils.plots_utils import atlas_label, get_color, save_plot

set_default_font_family()


@handle_plot_exception
def plot_num_den_weights(weights_hists: dict[str, hist.Hist], save_dir: str, save_prefix: str):
    plt.style.use(hep.style.ATLAS)

    fig, axs = plt.subplots(2, 5, figsize=(32, 12))
    axs = axs.flatten()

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

    colors = get_color_palette("cubehelix", len(labels))

    for i, (k, label) in enumerate(labels.items()):
        h = weights_hists[k]
        ax, label = axs[i], labels[k]
        plot_hist(h, ax=ax, label=label, histtype="step", lw=2, color=colors[i])

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.set_yscale("log")
        ax.legend(loc="upper right")

    atlas_label(axs[0], loc=0)

    save_str = f"{save_dir}/{save_prefix}weights"
    save_plot(fig, f"{save_str}.pdf", use_format="pdf")


@handle_plot_exception
def plot_num_den_hists(hists: dict[str, dict[str, hist.Hist]], save_dir: str, save_prefix: str) -> None:
    plt.style.use(hep.style.ATLAS)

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
            fig, ax = plt.subplots()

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

            atlas_label(ax, loc=0)
            figs.append(fig)
            plt.close(fig)

    with PdfPages(f"{save_dir}/{save_prefix}nn_reweighted.pdf") as pdf:
        for fig in figs:
            pdf.savefig(fig)


@handle_plot_exception
def plot_1d_density_ratio(
    mesh: list[np.ndarray],
    density: list[np.ndarray],
    met_const_bins: list[float],
    order_dct: dict[str, int],
    save_dir: str,
    save_prefix: str = "",
) -> None:
    plt.style.use(hep.style.ATLAS)
    set_default_font_family()

    if len(mesh) != len(density):
        raise RuntimeError("Mesh and density arrays must have the same length!")

    axs_dct = {}
    for met_const_bin in met_const_bins:
        axs_dct[met_const_bin] = plt.subplots(figsize=(8, 7))

    for i, (m, d) in enumerate(zip(mesh, density)):
        pt, met, eta = m[:, order_dct["pt"]], m[:, order_dct["met"]], m[:, order_dct["eta"]]
        met_const, eta_const = np.unique(met), np.unique(eta)

        if len(met_const) != 1 or len(eta_const) != 1:
            raise RuntimeError("Need constant met and eta slices!")
        else:
            met_const, eta_const = met_const[0], eta_const[0]

        _, ax = axs_dct[met_const]
        ax.plot(pt, d, label=rf"$\eta=$ {eta_const:.2f}", lw=2)
        ax.set_xlim(np.min(pt), np.max(pt))

    for k, fig_ax in axs_dct.items():
        fig, ax = fig_ax

        ax.set_title(r"$E_{\mathrm{T}}^{\mathrm{miss}}$ = " + f"{int(k)} GeV", fontsize=14)
        ax.set_xlabel(r"$p_{\mathrm{T}}$")
        ax.set_ylabel("Density")
        ax.set_xscale("log")
        ax.legend(fontsize=12, loc="upper right")

        ax.xaxis.set_tick_params(labelsize=16)
        ax.yaxis.set_tick_params(labelsize=16)

        atlas_label(ax, loc=0)

        save_plot(fig, f"{save_dir}/{save_prefix}density_met_{int(k)}.pdf", use_format="pdf")


@handle_plot_exception
def plot_2d_density_ratio(
    mesh: np.ndarray,
    density: np.ndarray,
    nbins: list[int],
    order_dct: dict[str, int],
    save_dir: str,
    save_prefix: str = "",
) -> None:
    plt.style.use("default")
    set_default_font_family()

    pt, met, eta = mesh[:, order_dct["pt"]], mesh[:, order_dct["met"]], mesh[:, order_dct["eta"]]
    pt_bins, met_bins = nbins[order_dct["pt"]], nbins[order_dct["met"]]

    eta_unique, eta_sliced_densities = np.unique(eta), []

    for eta_slice in eta_unique:
        mask = eta == eta_slice
        pt_slice, met_slice, density_slice = pt[mask], met[mask], density[mask]
        eta_sliced_densities.append(np.column_stack([pt_slice, met_slice, density_slice]))

    for eta_slice, density_slice in zip(eta_unique, eta_sliced_densities):
        fig, ax = plt.subplots(figsize=(6, 5))

        pt_slice, met_slice, density_slice = density_slice[:, 0], density_slice[:, 1], density_slice[:, 2]

        pt_slice, met_slice = pt_slice.reshape((pt_bins, met_bins)), met_slice.reshape((pt_bins, met_bins))
        density_slice = density_slice.reshape((pt_bins, met_bins))

        heatmap = ax.pcolor(pt_slice, met_slice, density_slice)

        ax.set_xlabel(r"$p_{\mathrm{T}}$")
        ax.set_ylabel(r"$E_{\mathrm{T}}^{\mathrm{miss}}$")

        ax.set_xscale("log")
        ax.set_yscale("log")

        eta_slice_str = f"{eta_slice:.2f}"

        cbar = plt.colorbar(heatmap, ax=ax)
        cbar.set_label(r"Density at $\eta = " + eta_slice_str + r"$")

        atlas_label(ax, loc=0)

        save_plot(fig, f"{save_dir}/{save_prefix}density_eta_{eta_slice_str}.pdf", use_format="pdf")
