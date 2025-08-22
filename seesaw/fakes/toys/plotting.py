import glob
import logging
import os

import h5py
import hist
import hydra
import matplotlib.pyplot as plt
import numpy as np
from f9columnar.utils.helpers import hist_to_unumpy
from omegaconf import DictConfig
from plothist import plot_data_model_comparison, plot_error_hist, plot_hist
from uncertainties import unumpy

from seesaw.fakes.training.tracker_plotting import save_plot
from seesaw.utils.helpers import setup_analysis_dirs
from seesaw.utils.loggers import log_hydra_config, setup_logger
from seesaw.utils.plots_utils import atlas_label, get_color


def load_saved_dataset(save_path: str) -> tuple[np.ndarray, list[str]]:
    hdf5_files = glob.glob(f"{save_path}.hdf5")

    piles = []

    if len(hdf5_files) > 1:
        for hdf5_file in hdf5_files:
            with h5py.File(hdf5_file, "r") as f:
                column_names = f["events"].dtype.names
                pile_dataset = np.stack([f["events"][col][:] for col in column_names], axis=1)
            piles.append(pile_dataset)
    else:
        with h5py.File(hdf5_files[0], "r") as f:
            groups = f["events"].keys()
            column_names = f["events"]["p0"].dtype.names

            for g in groups:
                pile_dataset = np.stack([f["events"][g][col][:] for col in column_names], axis=1)
                piles.append(pile_dataset)

    dataset = np.concatenate(piles, axis=0)

    if dataset[np.all(dataset == 0, axis=1)].shape[0] > 0:
        logging.warning("Dataset contains empty rows, which is not allowed!")

    logging.info(f"Loaded dataset with {dataset.shape[0]} events and {dataset.shape[1]} columns.")

    return dataset, column_names


def split_dataset(dataset: np.ndarray, column_names: list[str]) -> dict[str, np.ndarray]:
    data_label, mc_label = 1, 0
    loose_label, tight_label = 2, 0

    data_type_idx = column_names.index("data_type")
    toy_type_idx = column_names.index("toy_type")

    data_type_col = dataset[:, data_type_idx]
    toy_type_col = dataset[:, toy_type_idx]

    dataset = np.delete(dataset, [data_type_idx, toy_type_idx], axis=1)

    loose_data = dataset[(data_type_col == data_label) & (toy_type_col == loose_label)]
    tight_data = dataset[(data_type_col == data_label) & (toy_type_col == tight_label)]

    loose_mc = dataset[(data_type_col == mc_label) & (toy_type_col == loose_label)]
    tight_mc = dataset[(data_type_col == mc_label) & (toy_type_col == tight_label)]

    return {"loose_data": loose_data, "tight_data": tight_data, "loose_mc": loose_mc, "tight_mc": tight_mc}


def get_dataset_hists(
    data_dct: dict[str, np.ndarray], pt_min: float, pt_max: float, nbins: int
) -> tuple[np.ndarray, dict[str, hist.Hist]]:
    loose_data, tight_data, loose_mc, tight_mc = (
        data_dct["loose_data"],
        data_dct["tight_data"],
        data_dct["loose_mc"],
        data_dct["tight_mc"],
    )

    bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)

    loose_data_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())
    loose_data_h.fill(loose_data[:, 0], weight=loose_data[:, 1])

    tight_data_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())
    tight_data_h.fill(tight_data[:, 0], weight=tight_data[:, 1])

    loose_mc_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())
    loose_mc_h.fill(loose_mc[:, 0], weight=loose_mc[:, 1])

    tight_mc_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())
    tight_mc_h.fill(tight_mc[:, 0], weight=tight_mc[:, 1])

    return bins, {
        "loose_data": loose_data_h,
        "tight_data": tight_data_h,
        "loose_mc": loose_mc_h,
        "tight_mc": tight_mc_h,
    }


def get_binned_fake_factor(hists_dct: dict[str, hist.Hist]) -> tuple[np.ndarray, np.ndarray]:
    loose_data_h, tight_data_h, loose_mc_h, tight_mc_h = (
        hists_dct["loose_data"],
        hists_dct["tight_data"],
        hists_dct["loose_mc"],
        hists_dct["tight_mc"],
    )
    loose_data_unp = hist_to_unumpy(loose_data_h, zero_to_nan=False, flatten=True)
    tight_data_unp = hist_to_unumpy(tight_data_h, zero_to_nan=False, flatten=True)

    loose_mc_unp = hist_to_unumpy(loose_mc_h, zero_to_nan=False, flatten=True)
    tight_mc_unp = hist_to_unumpy(tight_mc_h, zero_to_nan=False, flatten=True)

    num = tight_data_unp - tight_mc_unp
    denom = loose_data_unp - loose_mc_unp

    ff = np.zeros_like(num)
    mask = unumpy.nominal_values(denom) != 0.0
    ff[mask] = num[mask] / denom[mask]

    ff_nom, ff_std = unumpy.nominal_values(ff), unumpy.std_devs(ff)

    return ff_nom, ff_std


def plot_saved_dataset(
    dataset_dct: dict[str, np.ndarray],
    hists_dct: dict[str, hist.Hist],
    weight_bins: int,
    save_path: str,
    atlas_marker: str | None = None,
) -> None:
    loose_data, tight_data, loose_mc, tight_mc = (
        dataset_dct["loose_data"],
        dataset_dct["tight_data"],
        dataset_dct["loose_mc"],
        dataset_dct["tight_mc"],
    )
    loose_data_h, tight_data_h, loose_mc_h, tight_mc_h = (
        hists_dct["loose_data"],
        hists_dct["tight_data"],
        hists_dct["loose_mc"],
        hists_dct["tight_mc"],
    )

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    plot_error_hist(loose_data_h, ax=axs[0], color="black", label="data loose")
    plot_hist(loose_mc_h, ax=axs[0], histtype="step", color="C0", linewidth=2, label="MC loose")

    plot_error_hist(tight_data_h, ax=axs[1], color="black", label="data tight")
    plot_hist(tight_mc_h, ax=axs[1], histtype="step", color="C0", linewidth=2, label="MC tight")

    for ax in axs:
        ax.set_ylabel("Events")
        ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.legend()

    if atlas_marker is not None:
        atlas_label(axs[0], llabel=atlas_marker, loc=0, fontsize=12)

    save_plot(fig, f"{save_path}/toy_dataset.pdf")

    data_weights = np.concatenate([loose_data[:, 1], tight_data[:, 1]])
    mc_weights = np.concatenate([loose_mc[:, 1], tight_mc[:, 1]])

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    axs[0].hist(data_weights, bins=weight_bins, histtype="step", color="C0", lw=1.8)
    axs[0].set_xlabel("Toy data weights")

    axs[1].hist(mc_weights, bins=weight_bins, histtype="step", color="C0", lw=1.8)
    axs[1].set_xlabel("Toy MC weights")

    for ax in axs:
        ax.set_ylabel("Events")
        ax.set_yscale("log")

    if atlas_marker is not None:
        atlas_label(axs[0], llabel=atlas_marker, loc=0, fontsize=12)

    save_plot(fig, f"{save_path}/toy_dataset_weights.pdf")


def plot_binned_fake_factor(
    hists_dct: dict[str, hist.Hist],
    ff_nom: np.ndarray,
    ff_std: np.ndarray,
    save_path: str,
    atlas_marker: str | None = None,
) -> None:
    loose_data_h = hists_dct["loose_data"]

    ff_nom, ff_std = get_binned_fake_factor(hists_dct)

    fig, ax = plt.subplots(figsize=(7, 6))

    centers = loose_data_h.axes[0].centers
    widths = loose_data_h.axes[0].widths / 2

    ax.errorbar(
        x=centers,
        xerr=widths,
        y=ff_nom,
        yerr=ff_std,
        fmt="o",
        color="C0",
        markersize=5,
        lw=2,
        linestyle="None",
    )

    ax.set_xlim(np.min(centers) - np.min(widths), np.max(centers) + np.max(widths))
    ax.set_xscale("log")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Toy fake factor")

    if atlas_marker is not None:
        atlas_label(ax, llabel=atlas_marker, loc=0, fontsize=12)

    save_plot(fig, f"{save_path}/toy_hist_fake_factor.pdf")


def plot_binned_fake_factor_closure(
    dataset_dct: dict[str, np.ndarray],
    hists_dct: dict[str, hist.Hist],
    ff_nom: np.ndarray,
    ff_bins: np.ndarray,
    save_path: str,
    atlas_marker: str | None = None,
) -> None:
    loose_data, _, loose_mc, _ = (
        dataset_dct["loose_data"],
        dataset_dct["tight_data"],
        dataset_dct["loose_mc"],
        dataset_dct["tight_mc"],
    )
    loose_data_h, tight_data_h, _, tight_mc_h = (
        hists_dct["loose_data"],
        hists_dct["tight_data"],
        hists_dct["loose_mc"],
        hists_dct["tight_mc"],
    )

    loose_mc, loose_mc_w = loose_mc[:, 0], loose_mc[:, 1]
    loose_data, loose_data_w = loose_data[:, 0], loose_data[:, 1]

    bins = loose_data_h.axes[0].edges

    loose_mc_bin_idx = np.clip(np.digitize(loose_mc, ff_bins) - 1, 0, len(ff_bins) - 2)
    loose_data_bin_idx = np.clip(np.digitize(loose_data, ff_bins) - 1, 0, len(ff_bins) - 2)

    loose_mc_bin_ff = ff_nom[loose_mc_bin_idx]
    loose_data_bin_ff = ff_nom[loose_data_bin_idx]

    loose_mc_ff_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())
    loose_data_ff_h = hist.Hist(hist.axis.Variable(bins), storage=hist.storage.Weight())

    loose_mc_ff_h.fill(loose_mc, weight=-loose_mc_w * loose_mc_bin_ff)
    loose_data_ff_h.fill(loose_data, weight=loose_data_w * loose_data_bin_ff)

    fake_counts = loose_data_ff_h + loose_mc_ff_h

    fig, ax, ax_comparison = plot_data_model_comparison(
        data_hist=tight_data_h,
        stacked_components=[tight_mc_h, fake_counts],
        stacked_labels=["MC", "Fakes"],
        stacked_colors=[get_color("Blue").rgb, get_color("Pink").rgb],
        xlabel=r"$\mathrm{toy}$ $p_{\mathrm{T}}$",
        ylabel=r"$\mathrm{Events}$",
        comparison="split_ratio",
        model_uncertainty=True,
        data_uncertainty_type="symmetrical",
    )
    fig.set_size_inches(6, 7.2)

    ax_comparison.set_ylim(0.5, 1.5)

    ax.legend()

    ax_comparison.set_xscale("log")

    ax.set_xscale("log")
    ax.set_yscale("log")

    if atlas_marker is not None:
        atlas_label(ax, llabel=atlas_marker, loc=0, fontsize=12)

    save_plot(fig, f"{save_path}/toy_hist_fake_factor_closure.pdf")


@hydra.main(
    config_path=os.path.join(os.environ["ANALYSIS_ML_CONFIG_DIR"], "fakes"),
    config_name="training_config",
    version_base=None,
)
def main(config: DictConfig):
    setup_logger(config.min_logging_level)

    setup_analysis_dirs(config, verbose=False)
    log_hydra_config(config)

    toy_dataset_config = config.dataset_config
    plotting_config = config.plotting_config.toy_plot

    dataset, column_names = load_saved_dataset(toy_dataset_config.files)
    dataset_dct = split_dataset(dataset, column_names)

    pt_min, pt_max = plotting_config.pt_min, plotting_config.pt_max

    _, hists_dct = get_dataset_hists(dataset_dct, pt_min, pt_max, plotting_config.dataset_bins)
    ff_bins_arr, hists_ff_dct = get_dataset_hists(dataset_dct, pt_min, pt_max, plotting_config.ff_bins)

    ff_nom, ff_std = get_binned_fake_factor(hists_ff_dct)

    logging.info("Plotting toy dataset and fake factors.")

    plots_path = f"{os.environ['ANALYSIS_ML_RESULTS_DIR']}/fakes_toy_plots"
    os.makedirs(plots_path, exist_ok=True)

    atlas_marker = plotting_config.get("atlas_label", None)

    plot_saved_dataset(dataset_dct, hists_dct, plotting_config.weight_bins, plots_path, atlas_marker)
    plot_binned_fake_factor(hists_ff_dct, ff_nom, ff_std, plots_path, atlas_marker)
    plot_binned_fake_factor_closure(dataset_dct, hists_dct, ff_nom, ff_bins_arr, plots_path, atlas_marker)


if __name__ == "__main__":
    main()
