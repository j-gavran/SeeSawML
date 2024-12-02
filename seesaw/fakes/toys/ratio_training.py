""" Toy example: ratio training"""

import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.loggers import setup_logger
from tqdm import tqdm
from uncertainties import unumpy as unp

from seesaw.fakes.toys.distributions import WeightedToyDistributions
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import NNClassifier, nn_reweight, prepare_dataloaders, train_subtraction_model


def get_hist_ratio(
    num, num_w, den, den_w, pt_min, pt_max, nbins, log_xscale=True, return_hist=False, return_bins=False
):
    if log_xscale:
        bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)
    else:
        bins = np.linspace(pt_min, pt_max, nbins)

    num_h = hist.Hist(hist.axis.Variable(bins, name="num"), storage=hist.storage.Weight())
    den_h = hist.Hist(hist.axis.Variable(bins, name="den"), storage=hist.storage.Weight())

    num_h.fill(num, weight=num_w)
    den_h.fill(den, weight=den_w)

    num_unp = unp.uarray(num_h.values(), np.sqrt(num_h.variances()))

    den_values = den_h.values()
    den_values[den_values == 0.0] = np.nan

    den_unp = unp.uarray(den_values, np.sqrt(den_h.variances()))

    ratio = num_unp / den_unp

    nom, std = unp.nominal_values(ratio), unp.std_devs(ratio)

    if return_hist:
        returns = [num_h, den_h, num_h.axes[0].centers, nom, std]
    else:
        returns = [num_h.axes[0].centers, nom, std]

    if return_bins:
        returns.append(bins)

    return returns


def get_nn_ratio(model, dataloader, device, num_label=1.0, den_label=0.0):
    model.eval()

    ratios = {"num_weights": [], "num": [], "den_weights": [], "den": [], "nn_num_weights": [], "nn_den_weights": []}

    for X, y, w in tqdm(dataloader, leave=False, desc="Getting ratio", total=len(dataloader)):
        X = X.to(device)

        num_mask = y == num_label
        X_num, w_num = X[num_mask], w[num_mask]

        den_mask = y == den_label
        X_den, w_den = X[den_mask], w[den_mask]

        model_w_num = nn_reweight(model, X_num)
        model_w_den = nn_reweight(model, X_den)

        ratios["nn_num_weights"].append(model_w_num)
        ratios["nn_den_weights"].append(model_w_den)

        ratios["num"].append(X_num.flatten().cpu().numpy())
        ratios["num_weights"].append(w_num.numpy())

        ratios["den"].append(X_den.flatten().cpu().numpy())
        ratios["den_weights"].append(w_den.numpy())

    for key, value in ratios.items():
        ratios[key] = np.concatenate(value)

    return ratios


def plot_input_ratio(num, num_w, den, den_w, pt_min, pt_max, nbins, save_dir, log_xscale=True):
    num_h, den_h, centers, nom, std = get_hist_ratio(
        num, num_w, den, den_w, pt_min, pt_max, nbins, log_xscale, return_hist=True
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [num_h, den_h],
        ax=ax,
        stack=False,
        histtype="errorbar",
        color=["black", "blue"],
        label=["Numerator", "Denominator"],
    )

    if log_xscale:
        ax.set_xscale("log")

    ax.set_yscale("log")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/input_ratio_distributions.pdf")

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.errorbar(
        x=centers,
        y=nom,
        yerr=std,
        fmt="o",
        color="black",
        linestyle="None",
        markersize=5,
        linewidth=1,
        label="Ratio",
    )

    if log_xscale:
        ax.set_xscale("log")

    ax.set_ylim(0.0, 2.0)

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Ratio")
    ax.legend()

    save_plot(fig, f"{save_dir}/input_ratio.pdf")


def plot_nn_ratio(num, num_w, den, den_w, num_nn_w, den_nn_w, pt_min, pt_max, nbins, save_dir, log_xscale=False):
    fig, axs = plt.subplots(1, 2, figsize=(16, 7))

    axs[0].hist(num_nn_w, bins=100, histtype="step", color="red", label="Den. NN weights")
    axs[1].hist(den_nn_w, bins=100, histtype="step", color="blue", label="Num. NN weights")

    for ax in axs:
        ax.legend()
        ax.set_xlabel("NN ratio")
        ax.set_ylabel("Events")

        ax.set_yscale("log")

    save_plot(fig, f"{save_dir}/nn_ratio_hist.pdf")

    if log_xscale:
        bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)
    else:
        bins = np.linspace(pt_min, pt_max, nbins)

    num_weighted_h = hist.Hist(hist.axis.Variable(bins, name="num_nn"), storage=hist.storage.Weight())
    num_weighted_h.fill(num, weight=num_nn_w)

    den_weighted_h = hist.Hist(hist.axis.Variable(bins, name="den_nn"), storage=hist.storage.Weight())
    den_weighted_h.fill(den, weight=den_nn_w)

    num_h = hist.Hist(hist.axis.Variable(bins, name="num"), storage=hist.storage.Weight())
    num_h.fill(num, weight=num_w)

    den_h = hist.Hist(hist.axis.Variable(bins, name="den"), storage=hist.storage.Weight())
    den_h.fill(den, weight=den_w)

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [den_h, den_weighted_h],
        ax=ax,
        stack=True,
        histtype="fill",
        label=["Denominator", "NN weighted den."],
    )

    hep.histplot(
        [num_h],
        ax=ax,
        stack=False,
        histtype="errorbar",
        label=["Numerator"],
    )

    if log_xscale:
        ax.set_xscale("log")

    ax.set_yscale("log")
    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/nn_ratio_reweighted.pdf")


if __name__ == "__main__":
    save_dir = "seesaw/fakes/plots/toys"
    os.makedirs(save_dir, exist_ok=True)

    setup_logger()

    plt.style.use(hep.style.ATLAS)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = {
        "dataloder_config": {
            "batch_size": 512,
            "num_workers": 24,
        },
        "training_config": {
            "device": device,
            "max_epochs": 5,
            "lr": 1e-3,
            "gamma": 1.0,
            "weight_decay": 1e-6,
            "loss_type": "ratio",
            "reduction": "mean",
        },
    }

    N_data, N_mc = 100_000, 100_000
    pt_min, pt_max, nbins = 10, 1000, 100
    log_xscale, log_yscale = True, True

    data_dist = WeightedToyDistributions("signal", "unity")
    data_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_data, d=0.001).weight()

    mc_dist = WeightedToyDistributions("signal", "unity")
    mc_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_mc, d=0.001).weight()

    data, data_w = data_dist.sampled_dist, data_dist.weights
    mc, mc_w = mc_dist.sampled_dist, mc_dist.weights

    num, num_w, num_label = mc, mc_w * 5.0, 1.0
    den, den_w, den_label = data, data_w, 0.0

    plot_input_ratio(num, num_w, den, den_w, pt_min, pt_max, nbins, save_dir, log_xscale)

    train_dataloader, val_dataloader, test_dataloader = prepare_dataloaders(
        num,
        den,
        num_w,
        den_w,
        config["dataloder_config"],
        neg_mc_weights=False,
        mc_label=num_label,
        data_label=den_label,
    )

    model = NNClassifier(input_dim=1, hidden_dim=512, num_layers=3, batchnorm=True)

    model, history = train_subtraction_model(
        model,
        train_dataloader,
        val_dataloader,
        config["training_config"],
    )

    plot_training_metrics(history, save_dir, prefix="ratio_")

    ratios = get_nn_ratio(model, test_dataloader, device, num_label=num_label, den_label=den_label)

    test_nn_num_w = ratios["nn_num_weights"]
    test_nn_den_w = ratios["nn_den_weights"]
    test_num_w = ratios["num_weights"]
    test_num = ratios["num"]
    test_den_w = ratios["den_weights"]
    test_den = ratios["den"]

    plot_nn_ratio(
        num=test_num,
        num_w=test_num_w,
        den=test_den,
        den_w=test_den_w,
        num_nn_w=test_nn_num_w,
        den_nn_w=test_nn_den_w,
        pt_min=pt_min,
        pt_max=pt_max,
        nbins=nbins,
        save_dir=save_dir,
        log_xscale=log_xscale,
    )
