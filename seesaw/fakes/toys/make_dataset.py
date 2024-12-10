import logging
import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
from f9columnar.utils.helpers import hist_to_unumpy, load_yaml
from f9columnar.utils.loggers import setup_logger
from plothist import plot_error_hist, plot_hist
from uncertainties import unumpy

from seesaw.fakes.toys.distributions import WeightedToyDistributions
from seesaw.fakes.toys.plotting import save_plot


def get_saved_data_mc(save_paths, split_by_label=True):
    # columns are 0: pt, 1: weight, 2: loose/tight label
    data = np.load(save_paths["data"])
    mc = np.load(save_paths["mc"])

    if split_by_label:
        loose_data = data[data[:, 2] == 0.0]
        tight_data = data[data[:, 2] == 1.0]

        loose_mc = mc[mc[:, 2] == 0.0]
        tight_mc = mc[mc[:, 2] == 1.0]

        return loose_data, tight_data, loose_mc, tight_mc
    else:
        return data, mc


def get_saved_data_mc_hist(pt_min, pt_max, nbins, loose_data, tight_data, loose_mc, tight_mc):
    bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)

    loose_data_h = hist.Hist(hist.axis.Variable(bins, name="loose_data"), storage=hist.storage.Weight())
    loose_data_h.fill(loose_data[:, 0], weight=loose_data[:, 1])

    tight_data_h = hist.Hist(hist.axis.Variable(bins, name="tight_data"), storage=hist.storage.Weight())
    tight_data_h.fill(tight_data[:, 0], weight=tight_data[:, 1])

    loose_mc_h = hist.Hist(hist.axis.Variable(bins, name="loose_mc"), storage=hist.storage.Weight())
    loose_mc_h.fill(loose_mc[:, 0], weight=loose_mc[:, 1])

    tight_mc_h = hist.Hist(hist.axis.Variable(bins, name="tight_mc"), storage=hist.storage.Weight())
    tight_mc_h.fill(tight_mc[:, 0], weight=tight_mc[:, 1])

    return loose_data_h, tight_data_h, loose_mc_h, tight_mc_h


def plot_saved_dataset(save_paths, save_plot_dir, pt_min, pt_max, nbins):
    loose_data, tight_data, loose_mc, tight_mc = get_saved_data_mc(save_paths)

    loose_data_h, tight_data_h, loose_mc_h, tight_mc_h = get_saved_data_mc_hist(
        pt_min, pt_max, nbins, loose_data, tight_data, loose_mc, tight_mc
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

    save_plot(fig, f"{save_plot_dir}/toy_dataset.pdf")

    data_weights = np.concatenate([loose_data[:, 1], tight_data[:, 1]])
    mc_weights = np.concatenate([loose_mc[:, 1], tight_mc[:, 1]])

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))

    axs[0].hist(data_weights, bins=100, histtype="step", color="C0", lw=1.8)
    axs[0].set_xlabel("Toy data weights")

    axs[1].hist(mc_weights, bins=100, histtype="step", color="C0", lw=1.8)
    axs[1].set_xlabel("Toy MC weights")

    for ax in axs:
        ax.set_ylabel("Entries")
        ax.set_yscale("log")

    save_plot(fig, f"{save_plot_dir}/toy_dataset_weights.pdf")


def get_binned_fake_factor(loose_data_h, tight_data_h, loose_mc_h, tight_mc_h):
    loose_data_unp = hist_to_unumpy(loose_data_h, zero_to_nan=True, flatten=True)
    tight_data_unp = hist_to_unumpy(tight_data_h, zero_to_nan=True, flatten=True)

    loose_mc_unp = hist_to_unumpy(loose_mc_h, zero_to_nan=True, flatten=True)
    tight_mc_unp = hist_to_unumpy(tight_mc_h, zero_to_nan=True, flatten=True)

    ff = (tight_data_unp - tight_mc_unp) / (loose_data_unp - loose_mc_unp)

    ff_nom, ff_std = unumpy.nominal_values(ff), unumpy.std_devs(ff)

    return ff_nom, ff_std


def plot_binned_fake_factor(save_paths, save_plot_dir, pt_min, pt_max, nbins, return_ax=False):
    loose_data, tight_data, loose_mc, tight_mc = get_saved_data_mc(save_paths)

    loose_data_h, tight_data_h, loose_mc_h, tight_mc_h = get_saved_data_mc_hist(
        pt_min, pt_max, nbins, loose_data, tight_data, loose_mc, tight_mc
    )

    ff_nom, ff_std = get_binned_fake_factor(loose_data_h, tight_data_h, loose_mc_h, tight_mc_h)

    fig, ax = plt.subplots(figsize=(8, 7))

    centers = loose_data_h.axes[0].centers
    widths = loose_data_h.axes[0].widths / 2

    ax.errorbar(
        x=centers,
        xerr=widths,
        y=ff_nom,
        yerr=ff_std,
        fmt="o",
        color="black",
        markersize=3,
        lw=1,
        linestyle="None",
        label="Binned",
    )

    ax.set_xlim(np.min(centers) - np.min(widths), np.max(centers) + np.max(widths))
    ax.set_xscale("log")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Toy fake factor")

    ax.legend()

    if return_ax:
        return fig, ax
    else:
        save_plot(fig, f"{save_plot_dir}/toy_hist_fake_factor.pdf")


def plot_binned_fake_factor_closure(save_paths, save_plot_dir, pt_min, pt_max, nbins):
    loose_data, tight_data, loose_mc, tight_mc = get_saved_data_mc(save_paths)

    loose_data_h, tight_data_h, loose_mc_h, tight_mc_h = get_saved_data_mc_hist(
        pt_min, pt_max, nbins, loose_data, tight_data, loose_mc, tight_mc
    )

    loose_mc, loose_mc_w = loose_mc[:, 0], loose_mc[:, 1]
    loose_data, loose_data_w = loose_data[:, 0], loose_data[:, 1]

    ff_nom, _ = get_binned_fake_factor(loose_data_h, tight_data_h, loose_mc_h, tight_mc_h)

    bins = loose_data_h.axes[0].edges

    loose_mc_bin_idx = np.digitize(loose_mc, bins) - 1
    loose_data_bin_idx = np.digitize(loose_data, bins) - 1

    loose_mc_bin_ff = ff_nom[loose_mc_bin_idx]
    loose_data_bin_ff = ff_nom[loose_data_bin_idx]

    loose_mc_counts = np.bincount(
        loose_mc_bin_idx,
        weights=loose_mc_w * loose_mc_bin_ff,
        minlength=len(bins) - 1,
    )
    loose_data_counts = np.bincount(
        loose_data_bin_idx,
        weights=loose_data_w * loose_data_bin_ff,
        minlength=len(bins) - 1,
    )

    fake_counts = loose_data_counts - loose_mc_counts

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [tight_mc_h, fake_counts],
        ax=ax,
        stack=True,
        histtype="fill",
        bins=bins,
        label=["MC", "Fakes"],
    )
    plot_error_hist(tight_data_h, ax=ax, color="black", label="data")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Events")

    ax.legend()

    ax.set_xscale("log")
    ax.set_yscale("log")

    save_plot(fig, f"{save_plot_dir}/toy_hist_fake_factor_closure.pdf")


def make_dataset(N_loose_data, N_tight_data, N_loose_mc, N_tight_mc, pt_min, pt_max, save_paths, dist_params):
    """Make toy dataset with loose and tight labels for data and mc samples."""

    N_data = N_loose_data + N_tight_data
    N_mc = N_loose_mc + N_tight_mc

    logging.info(f"Making toy dataset with {N_data + N_mc} samples.")

    data_params, mc_params = dist_params["data"], dist_params["mc"]

    # sample data and mc
    data_dist = WeightedToyDistributions(data_params["dist"].pop("name"), data_params["weight"].pop("name"))
    data_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_data, **data_params["dist"])
    data_dist.weight(**data_params["weight"])

    mc_dist = WeightedToyDistributions(mc_params["dist"].pop("name"), mc_params["weight"].pop("name"))
    mc_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_mc, **mc_params["dist"])
    mc_dist.weight(**mc_params["weight"])

    # split data and mc into loose and tight
    data_loose, data_loose_w = data_dist.sampled_dist[:N_loose_data], data_dist.weights[:N_loose_data]
    data_tight, data_tight_w = data_dist.sampled_dist[N_loose_data:], data_dist.weights[N_loose_data:]

    mc_loose, mc_loose_w = mc_dist.sampled_dist[:N_loose_mc], mc_dist.weights[:N_loose_mc]
    mc_tight, mc_tight_w = mc_dist.sampled_dist[N_loose_mc:], mc_dist.weights[N_loose_mc:]

    # assign data loose/tight labels
    data_loose_tight_label = np.empty(N_data)
    # 0.0 for loose, 1.0 for tight
    data_loose_tight_label[:N_loose_data] = 0.0
    data_loose_tight_label[N_loose_data:] = 1.0

    # make data array
    X_data_loose = np.column_stack([data_loose, data_loose_w])
    X_data_tight = np.column_stack([data_tight, data_tight_w])
    X_data = np.concatenate([X_data_loose, X_data_tight], axis=0)
    X_data = np.column_stack([X_data, data_loose_tight_label])

    # assign mc loose/tight labels
    mc_loose_tight = np.empty(N_mc)
    # 0.0 for loose, 1.0 for tight
    mc_loose_tight[:N_loose_mc] = 0.0
    mc_loose_tight[N_loose_mc:] = 1.0

    # make mc array
    X_mc_loose = np.column_stack([mc_loose, mc_loose_w])
    X_mc_tight = np.column_stack([mc_tight, mc_tight_w])
    X_mc = np.concatenate([X_mc_loose, X_mc_tight], axis=0)
    X_mc = np.column_stack([X_mc, mc_loose_tight])

    # shuffle data and mc
    suffle_data_idx = np.random.permutation(N_data)
    suffle_mc_idx = np.random.permutation(N_mc)

    X_data = X_data[suffle_data_idx]
    X_mc = X_mc[suffle_mc_idx]

    # save data and mc to npy files on disk
    logging.info(f"Saving toy dataset to {save_paths['data']} and {save_paths['mc']}.")

    np.save(save_paths["data"], X_data)
    np.save(save_paths["mc"], X_mc)


if __name__ == "__main__":
    config = load_yaml("seesaw/fakes/toys/toy_config.yaml")

    setup_logger(config["min_logging_level"])

    toy_dataset_config = config["toy_dataset"]
    dist_params = toy_dataset_config["distributions"]

    save_data_path = toy_dataset_config["save_data_path"]
    save_mc_path = toy_dataset_config["save_mc_path"]

    os.makedirs(os.path.dirname(save_data_path), exist_ok=True)
    os.makedirs(os.path.dirname(save_mc_path), exist_ok=True)

    if os.path.exists(save_data_path) and os.path.exists(save_mc_path):
        plot_only = True
    else:
        plot_only = False

    N_loose_data, N_tight_data, N_loose_mc, N_tight_mc = (
        int(toy_dataset_config["N"]["loose_data"]),
        int(toy_dataset_config["N"]["tight_data"]),
        int(toy_dataset_config["N"]["loose_mc"]),
        int(toy_dataset_config["N"]["tight_mc"]),
    )
    pt_min, pt_max = dist_params["pt_min"], dist_params["pt_max"]

    mc_data_ratio = (N_loose_mc + N_tight_mc) / (N_loose_data + N_tight_data)
    tight_loose_ratio = (N_tight_data + N_tight_mc) / (N_loose_data + N_loose_mc)

    mc_prob = (N_loose_mc + N_tight_mc) / (N_loose_data + N_tight_data + N_loose_mc + N_tight_mc)
    tight_prob = (N_tight_data + N_tight_mc) / (N_loose_data + N_tight_data + N_loose_mc + N_tight_mc)

    logging.info(f"MC/Data ratio: {mc_data_ratio:.3f}, tight/loose ratio: {tight_loose_ratio:.3f}.")
    logging.info(f"MC probability: {mc_prob:.3f}, tight probability: {tight_prob:.3f}.")

    save_paths = {"data": save_data_path, "mc": save_mc_path}

    if not plot_only:
        make_dataset(N_loose_data, N_tight_data, N_loose_mc, N_tight_mc, pt_min, pt_max, save_paths, dist_params)

    plotting_dir = toy_dataset_config["plots"]["dir"]
    os.makedirs(plotting_dir, exist_ok=True)

    dataset_bins, ff_bins = toy_dataset_config["plots"]["dataset_bins"], toy_dataset_config["plots"]["ff_bins"]

    logging.info("Plotting toy dataset and fake factors.")

    plt.style.use(hep.style.ATLAS)

    plot_saved_dataset(save_paths, plotting_dir, pt_min, pt_max, dataset_bins)

    plot_binned_fake_factor(save_paths, plotting_dir, pt_min, pt_max, ff_bins)

    plot_binned_fake_factor_closure(save_paths, plotting_dir, pt_min, pt_max, ff_bins)
