from __future__ import annotations

import os

import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import hist_to_unumpy, load_pickle, set_default_font_family
from f9columnar.utils.loggers import setup_logger
from hist import Hist
from plothist import get_color_palette
from uncertainties import unumpy


class ElectronFakeFactorCalculator:
    def __init__(
        self,
        analysis_dir: str,
        loose_hists_name: str,
        tight_hists_name: str,
        ff_var_name: str = "el_ff",
    ) -> None:
        self.analysis_dir = analysis_dir
        self.loose_hists_name, self.tight_hists_name = loose_hists_name, tight_hists_name
        self.ff_var_name = ff_var_name

        self.mc_loose_hist: Hist
        self.mc_tight_hist: Hist
        self.data_loose_hist: Hist
        self.data_tight_hist: Hist

        self.axes_names: tuple[str]
        self.centers: np.ndarray
        self.widths: np.ndarray

        self.ff = None

    def init(self) -> ElectronFakeFactorCalculator:
        self.mc_loose_hist, self.mc_tight_hist, self.data_loose_hist, self.data_tight_hist = self._get_hists()
        self.axes_names = self._get_axes_names()
        self.pt_centers, self.pt_widths = self._get_centers_widths()

        return self

    def _get_hists(self) -> tuple[Hist, Hist, Hist, Hist]:
        loose_hists = load_pickle(f"{self.analysis_dir}/data/{self.loose_hists_name}")
        tight_hists = load_pickle(f"{self.analysis_dir}/data/{self.tight_hists_name}")

        mc_loose_hist, data_loose_hist = loose_hists["mc"][self.ff_var_name], loose_hists["data"][self.ff_var_name]
        mc_tight_hist, data_tight_hist = tight_hists["mc"][self.ff_var_name], tight_hists["data"][self.ff_var_name]

        return mc_loose_hist, mc_tight_hist, data_loose_hist, data_tight_hist

    def _get_axes_names(self) -> tuple[str]:
        axes_names = self.mc_loose_hist.axes.name

        if "pt" not in axes_names[0]:
            raise ValueError("First axis must be pt.")

        return axes_names

    def _get_centers_widths(self) -> tuple[np.ndarray, np.ndarray]:
        pt_centers = self.mc_loose_hist.axes[self.axes_names[0]].centers
        pt_widths = self.mc_loose_hist.axes[self.axes_names[0]].widths / 2

        return pt_centers, pt_widths

    def calculate_fake_factors(
        self, eta_bin_idx: int, met_bin_idx: int, return_nom_std: bool = False
    ) -> tuple[np.ndarray, np.ndarray] | unumpy.uarray:
        mc_loose_unp = hist_to_unumpy(
            self.mc_loose_hist[:, eta_bin_idx, met_bin_idx],
            zero_to_nan=True,
            flatten=True,
        )
        mc_tight_unp = hist_to_unumpy(
            self.mc_tight_hist[:, eta_bin_idx, met_bin_idx],
            zero_to_nan=True,
            flatten=True,
        )

        data_loose_unp = hist_to_unumpy(
            self.data_loose_hist[:, eta_bin_idx, met_bin_idx],
            zero_to_nan=True,
            flatten=True,
        )
        data_tight_unp = hist_to_unumpy(
            self.data_tight_hist[:, eta_bin_idx, met_bin_idx],
            zero_to_nan=True,
            flatten=True,
        )

        self.ff = (data_tight_unp - mc_tight_unp) / (data_loose_unp - mc_loose_unp)

        if return_nom_std:
            ff_nom, ff_std = unumpy.nominal_values(self.ff), unumpy.std_devs(self.ff)
            return ff_nom, ff_std
        else:
            return self.ff


# TODO: rewrite this class to make it better
class ElectronFakeFactorPlot:
    def __init__(
        self,
        centers: np.ndarray | list[np.ndarray],
        widths: np.ndarray | list[np.ndarray],
        ff_nom: np.ndarray | list[np.ndarray],
        ff_std: np.ndarray | list[np.ndarray],
        figsize: tuple = (8, 7),
        save_dir: str | None = None,
    ):
        self.centers, self.widths = centers, widths
        self.ff_nom, self.ff_std = ff_nom, ff_std
        self.save_dir = save_dir

        self.fig, self.ax = plt.subplots(figsize=figsize)

    def _plot(
        self,
        centers: np.ndarray,
        widths: np.ndarray,
        ff_nom: np.ndarray,
        ff_std: np.ndarray,
        color: str = "k",
        label: str | None = None,
    ) -> ElectronFakeFactorPlot:
        self.ax.errorbar(
            x=centers,
            y=ff_nom,
            xerr=widths,
            yerr=ff_std,
            color=color,
            markersize=3,
            label=label,
            linestyle="None",
        )
        return self

    def plot(
        self,
        labels: str | list[str] | None = None,
        from_list: bool = False,
        color_palette: str = "cubehelix",
        logx: bool = False,
        rlabel: str = "",
        close: bool = True,
        save: str = "",
    ) -> None:
        if not from_list:
            centers, widths, ff_nom, ff_std = [self.centers], [self.widths], [self.ff_nom], [self.ff_std]  # type: ignore
        else:
            centers, widths, ff_nom, ff_std = self.centers, self.widths, self.ff_nom, self.ff_std  # type: ignore

        n_plots = len(centers)

        if type(labels) is str:
            labels = [labels] * n_plots

        colors = get_color_palette(color_palette, n_plots)

        set_default_font_family()

        for i in range(n_plots):
            self._plot(centers[i], widths[i], ff_nom[i], ff_std[i], color=colors[i], label=labels[i])  # type: ignore

        self.ax.set_xlabel(r"Electron $p_{\mathrm{T}}$ [GeV]")
        self.ax.set_ylabel("Fake Factor")

        if logx:
            self.ax.set_xscale("log")

        hep.atlas.label(
            loc=0,
            llabel="Internal",
            rlabel=rlabel,
            ax=self.ax,
            fontsize=12,
            fontname="Latin Modern sans",
        )

        self.ax.legend(fontsize=12, loc="lower left")

        self.fig.tight_layout()

        if self.save_dir and save is not None:
            if save != "":
                self.fig.savefig(f"{self.save_dir}/el_ff_{save}.pdf")
            else:
                self.fig.savefig(f"{self.save_dir}/el_ff.pdf")

        if close:
            plt.close()


if __name__ == "__main__":
    setup_logger(min_level="info")

    analysis_dir = "seesaw/fakes"

    os.makedirs(f"{analysis_dir}/plots/el_fakes", exist_ok=True)

    # calculate and plot fake factors

    ff_calculator = ElectronFakeFactorCalculator(
        analysis_dir,
        loose_hists_name="el_loose_binned_fakes_merged_hists.p",
        tight_hists_name="el_tight_binned_fakes_merged_hists.p",
    )
    ff_calculator.init()

    pt_centers, pt_widths = ff_calculator.pt_centers, ff_calculator.pt_widths

    eta_bins = [0.0, 0.7, 1.37, 1.52, 2.01, 2.47]
    met_bin_idx = 1

    ff_noms, ff_stds, labels, centers, widths = [], [], [], [], []

    for i, eta in enumerate(eta_bins[:-1]):
        if eta == 1.37:
            continue

        ff_nom, ff_std = ff_calculator.calculate_fake_factors(
            return_nom_std=True, eta_bin_idx=i, met_bin_idx=met_bin_idx
        )

        ff_noms.append(ff_nom)
        ff_stds.append(ff_std)

        if met_bin_idx == 0:
            label = rf"{eta_bins[i]} $<|\eta|<$ {eta_bins[i + 1]}" + r",  $E^{\mathrm{miss}}_{\mathrm{T}} < 25$ GeV"
        else:
            label = rf"{eta_bins[i]} $<|\eta|<$ {eta_bins[i + 1]}" + r",  $E^{\mathrm{miss}}_{\mathrm{T}} > 25$ GeV"

        labels.append(label)

        centers.append(pt_centers)
        widths.append(pt_widths)

    ff_plot = ElectronFakeFactorPlot(
        centers,
        widths,
        ff_noms,
        ff_stds,
        save_dir=f"{analysis_dir}/plots/el_fakes",
        figsize=(7, 6),
    )
    ff_plot.plot(from_list=True, labels=labels, logx=True, save=str(met_bin_idx))
