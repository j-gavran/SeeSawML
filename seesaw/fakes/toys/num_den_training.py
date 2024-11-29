""" Toy example: numerator/denominator training"""

import logging

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.loggers import setup_logger
from uncertainties import unumpy as unp

from seesaw.fakes.toys.distributions import WeightedToyDistributions
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import NNClassifier, get_reweighted, prepare_data, subtraction_loss, train_model


def plot_training_inpust(data, data_w, mc, mc_w, logy=True):
    plt.figure(figsize=(8, 7))

    plt.hist(data, weights=data_w, bins=100, histtype="step", label="Data", lw=2, color="black")
    plt.hist(mc, weights=mc_w, bins=100, histtype="step", label="MC", lw=2, color="blue")

    if logy:
        plt.yscale("log")
    plt.xlabel("Toy variable")
    plt.ylabel("Events")
    plt.legend()
    plt.tight_layout()
    plt.savefig("seesaw/fakes/toys/plots/training_input_data.pdf")
    plt.close()

    fig, axs = plt.subplots(1, 2, figsize=(18, 7))

    axs[0].hist(data_w, bins=100, histtype="step", label="Data", lw=2, color="black")
    axs[1].hist(mc_w, bins=100, histtype="step", label="MC", lw=2, color="blue")

    for ax in axs:
        if logy:
            ax.set_yscale("log")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.legend()

    plt.tight_layout()
    save_plot(fig, "seesaw/fakes/toys/plots/training_input_weights.pdf")


def plot_all_weights(mc_w, data_w, nn_w, log_yscale=True):
    fig, axs = plt.subplots(1, 4, figsize=(36, 8))

    axs[0].hist(data_w, bins=100, histtype="step", label="Data weights", lw=2, color="black")
    axs[1].hist(mc_w, bins=100, histtype="step", label="MC weights", lw=2, color="blue")
    axs[2].hist(nn_w, bins=100, histtype="step", label="NN weights", lw=2, color="green")
    axs[3].hist(nn_w * data_w, bins=100, histtype="step", label="Reweighted data weights", lw=2, color="red")

    for ax in axs:
        if log_yscale:
            ax.set_yscale("log")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.legend()

    fig.tight_layout()
    fig.savefig("seesaw/fakes/toys/plots/weights_reweighted.pdf")
    plt.close()


def plot_reweighted_outputs(mc, data, mc_w, data_w, nn_w, pt_min, pt_max, nbins, log_xscale, log_yscale=True):
    if log_xscale:
        bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)
    else:
        bins = np.linspace(pt_min, pt_max, nbins)

    mc_h = hist.Hist(hist.axis.Variable(bins, name="mc"), storage=hist.storage.Weight())
    data_h = hist.Hist(hist.axis.Variable(bins, name="data"), storage=hist.storage.Weight())
    reweighed_h = hist.Hist(hist.axis.Variable(bins, name="mc_reweighted"), storage=hist.storage.Weight())

    mc_h.fill(mc, weight=-mc_w)
    data_h.fill(data, weight=data_w)
    reweighed_h.fill(data, weight=nn_w * data_w)

    mc_h_unp = unp.uarray(mc_h.values(), np.sqrt(mc_h.variances()))
    data_h_unp = unp.uarray(data_h.values(), np.sqrt(data_h.variances()))
    sub_h_unp = data_h_unp - mc_h_unp

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [data_h, mc_h, reweighed_h],
        ax=ax,
        stack=False,
        histtype="errorbar",
        color=["black", "blue", "red"],
        label=["Data", "MC", "NN reweighted"],
    )

    ax.errorbar(
        x=mc_h.axes[0].centers,
        y=unp.nominal_values(sub_h_unp),
        yerr=unp.std_devs(sub_h_unp),
        fmt="o",
        color="green",
        linestyle="None",
        markersize=5,
        linewidth=1,
        label="Data - MC",
    )

    if log_xscale:
        ax.set_xscale("log")

    if log_yscale:
        ax.set_yscale("log")

    ax.set_ylim(1e-1, np.max(data_h.values()) * 1.5)

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Events")
    ax.legend()

    fig.tight_layout()

    if log_xscale:
        fig.savefig("seesaw/fakes/toys/plots/data_mc_reweighted_log.pdf")
    else:
        fig.savefig("seesaw/fakes/toys/plots/data_mc_reweighted.pdf")


if __name__ == "__main__":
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
            "max_epochs": 10,
            "lr": 1e-3,
            "gamma": 1.0,
            "weight_decay": 1e-6,
        },
    }

    N_data, N_mc = 10_000, 100_000
    pt_min, pt_max, nbins = 10, 1000, 100
    log_xscale, log_yscale = True, True

    data_dist = WeightedToyDistributions("signal", "lognormal")
    data_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_data, d=0.001).weight()

    mc_dist = WeightedToyDistributions("signal", "normal")
    mc_dist.sample(x_min=pt_min, x_max=pt_max, n_samples=N_mc, d=0.001).weight(mean=0.8, sigma=0.02)

    data, data_w = data_dist.sampled_dist, data_dist.weights
    mc, mc_w = mc_dist.sampled_dist, mc_dist.weights

    logging.info(f"Data: {data.shape}, MC: {mc.shape}")

    plot_training_inpust(data, data_w, mc, mc_w, logy=True)

    train_dataloader, val_dataloader, test_dataloader = prepare_data(mc, data, mc_w, data_w, config["dataloder_config"])

    model = NNClassifier(input_dim=1, hidden_dim=512, num_layers=3, batchnorm=True)

    logging.info("Model architecture:")
    logging.info(model)

    model, history = train_model(
        model,
        train_dataloader,
        val_dataloader,
        subtraction_loss,
        config["training_config"],
    )

    plot_training_metrics(history, save_dir="seesaw/fakes/toys/plots")

    reweighted_dct = get_reweighted(model, test_dataloader, device)

    nn_w = reweighted_dct["nn_weights"]
    mc = reweighted_dct["mc"]
    data = reweighted_dct["data"]
    mc_w = reweighted_dct["mc_weights"]
    data_w = reweighted_dct["data_weights"]

    plot_all_weights(mc_w, data_w, nn_w, log_yscale=log_yscale)

    plot_reweighted_outputs(
        mc, data, mc_w, data_w, nn_w, pt_min, pt_max, nbins, log_xscale=log_xscale, log_yscale=log_yscale
    )
