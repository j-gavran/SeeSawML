from typing import Any

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import handle_plot_exception, set_default_font_family
from plothist import plot_hist
from uncertainties import unumpy as unp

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
    plt.style.use(hep.style.ATLAS)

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


@handle_plot_exception
def plot_num_den_hists(hists: dict[str, dict[str, hist.Hist]], save_dir: str, save_prefix: str) -> None:
    plt.style.use(hep.style.ATLAS)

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
                markersize=2,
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
            markersize=2,
        )

        hep.histplot(
            [data_h, mc_h, mc_reweighted_h],
            ax=axs[1],
            stack=False,
            histtype="errorbar",
            color=["black", "blue", "red"],
            label=["Data", "MC", "NN MC reweighted"],
            marker="o",
            markersize=2,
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

    for m, d in zip(mesh, density):
        pt, met, eta = m[:, order_dct["pt"]], m[:, order_dct["met"]], m[:, order_dct["eta"]]
        met_const, eta_const = np.unique(met), np.unique(eta)

        if len(met_const) != 1 or len(eta_const) != 1:
            raise RuntimeError("Need constant met and eta slices!")
        else:
            met_const, eta_const = met_const[0], eta_const[0]

        _, ax = axs_dct[met_const]
        ax.plot(pt, d, label=rf"$\eta=$ {eta_const:.2f}", lw=2)

    for k, fig_ax in axs_dct.items():
        fig, ax = fig_ax

        ax.set_title(r"$E_{\mathrm{T}}^{\mathrm{miss}}$ = " + f"{int(k)} GeV", fontsize=14)
        ax.set_xlabel(r"$p_{\mathrm{T}}$")
        ax.set_ylabel("Density")
        ax.set_xscale("log")
        ax.legend(fontsize=12, loc="upper right")

        ax.xaxis.set_tick_params(labelsize=16)
        ax.yaxis.set_tick_params(labelsize=16)

        save_plot(fig, f"{save_dir}/{save_prefix}density_met_{int(k)}.png", use_format="png", dpi=200)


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

        save_plot(fig, f"{save_dir}/{save_prefix}density_eta_{eta_slice_str}.png", use_format="png", dpi=200)
