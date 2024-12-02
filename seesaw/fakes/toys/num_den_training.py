"""Toy example: numerator/denominator training"""

import logging
import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.loggers import setup_logger
from tqdm import tqdm
from uncertainties import unumpy as unp

from seesaw.fakes.toys.make_dataset import get_saved_data_mc
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import (
    NNClassifier,
    nn_reweight,
    prepare_subtraction_dataloaders,
    train_subtraction_model,
)


def get_nn_reweighted(model, dataloader, device, mc_label=1.0, data_label=0.0):
    model.eval()

    reweighted = {"mc_weights": [], "mc": [], "data_weights": [], "data": [], "nn_weights": []}

    for X, y, w in tqdm(dataloader, leave=False, desc="Getting weights", total=len(dataloader)):
        X = X.to(device)

        mc_mask = y == mc_label
        X_mc, w_mc = X[mc_mask], w[mc_mask]

        data_mask = y == data_label
        X_data, w_data = X[data_mask], w[data_mask]

        model_w = nn_reweight(model, X_data)

        reweighted["mc"].append(X_mc.flatten().cpu().numpy())
        reweighted["mc_weights"].append(w_mc.numpy())
        reweighted["nn_weights"].append(model_w)

        reweighted["data"].append(X_data.flatten().cpu().numpy())
        reweighted["data_weights"].append(w_data.numpy())

    for key, value in reweighted.items():
        reweighted[key] = np.concatenate(value)

    return reweighted


def plot_training_inputs(data, data_w, mc, mc_w, save_dir, save_prefix="", logy=True):
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.hist(data, weights=data_w, bins=100, histtype="step", label="Data", lw=2, color="black")
    ax.hist(mc, weights=mc_w, bins=100, histtype="step", label="MC", lw=2, color="blue")

    if logy:
        ax.set_yscale("log")

    ax.set_xlabel("Toy variable")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/{save_prefix}training_input_mc_data.pdf")

    fig, axs = plt.subplots(1, 2, figsize=(18, 7))

    axs[0].hist(data_w, bins=100, histtype="step", label="Data", lw=2, color="black")
    axs[1].hist(mc_w, bins=100, histtype="step", label="MC", lw=2, color="blue")

    for ax in axs:
        if logy:
            ax.set_yscale("log")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.legend()

    save_plot(fig, f"{save_dir}/{save_prefix}training_input_weights.pdf")


def plot_all_weights(mc_w, data_w, nn_w, save_dir, log_yscale=True, save_prefix=""):
    fig, axs = plt.subplots(2, 2, figsize=(18, 16))
    axs = axs.flatten()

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

    save_plot(fig, f"{save_dir}/{save_prefix}all_weights.pdf")


def plot_reweighted_outputs(
    mc,
    data,
    mc_weights,
    data_weights,
    nn_weights,
    pt_min,
    pt_max,
    nbins,
    save_dir,
    log_xscale=False,
    log_yscale=True,
    save_prefix="",
):
    if log_xscale:
        bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)
    else:
        bins = np.linspace(pt_min, pt_max, nbins)

    mc_h = hist.Hist(hist.axis.Variable(bins, name="mc"), storage=hist.storage.Weight())
    data_h = hist.Hist(hist.axis.Variable(bins, name="data"), storage=hist.storage.Weight())
    reweighed_h = hist.Hist(hist.axis.Variable(bins, name="mc_reweighted"), storage=hist.storage.Weight())

    mc_h.fill(mc, weight=-mc_weights)
    data_h.fill(data, weight=data_weights)
    reweighed_h.fill(data, weight=nn_weights * data_weights)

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
        fig.savefig(f"{save_dir}/{save_prefix}nn_data_mc_reweighted_log.pdf")
    else:
        fig.savefig(f"{save_dir}/{save_prefix}nn_data_mc_reweighted.pdf")


def train_num_den_nn(data_X, mc_X, plots_save_dir, mode, config):
    if mode not in ["num", "den"]:
        raise ValueError("Mode should be either 'num' or 'den'")

    if mode == "num":
        logging.info("[green]Starting training numerator NN![/green]")
    else:
        logging.info("[green]Starting training denominator NN![/green]")

    data, data_w = data_X[:, 0], data_X[:, 1]
    mc, mc_w = mc_X[:, 0], mc_X[:, 1]

    dataloader_config = config["dataloder_config"]
    model_config = config["model_config"]
    training_config = config["training_config"]
    plotting_config = config["plotting_config"]

    plot_training_inputs(data, data_w, mc, mc_w, plots_save_dir, save_prefix=f"{mode}_", logy=True)

    train_dataloader, val_dataloader, test_dataloader = prepare_subtraction_dataloaders(
        mc=mc,
        data=data,
        mc_weights=mc_w,
        data_weights=data_w,
        config=dataloader_config,
        train_split=training_config["train_split"],
        val_split=training_config["val_split"],
    )

    model = NNClassifier(
        input_dim=1,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        batchnorm=model_config["batchnorm"],
    )

    model, history = train_subtraction_model(model, train_dataloader, val_dataloader, training_config)

    model_save_path = f"{training_config['model_save_path']}/"
    model_save_name = os.path.join(model_save_path, f"{mode}_nn_model.pt")
    os.makedirs(model_save_path, exist_ok=True)

    logging.info(f"Training done, saving model {model_save_name}")
    torch.save(model.state_dict(), model_save_name)

    plot_training_metrics(history, plots_save_dir, save_prefix=f"{mode}_")

    reweighted_dct = get_nn_reweighted(model, test_dataloader, device=training_config["device"])

    test_nn_w = reweighted_dct["nn_weights"]
    test_mc = reweighted_dct["mc"]
    test_data = reweighted_dct["data"]
    test_mc_w = reweighted_dct["mc_weights"]
    test_data_w = reweighted_dct["data_weights"]

    plot_all_weights(
        test_mc_w,
        test_data_w,
        test_nn_w,
        plots_save_dir,
        log_yscale=plotting_config["log_yscale"],
        save_prefix=f"{mode}_",
    )

    plot_reweighted_outputs(
        test_mc,
        test_data,
        test_mc_w,
        test_data_w,
        test_nn_w,
        pt_min=plotting_config["pt_min"],
        pt_max=plotting_config["pt_max"],
        nbins=plotting_config["nbins"],
        save_dir=plots_save_dir,
        log_xscale=plotting_config["log_xscale"],
        log_yscale=plotting_config["log_yscale"],
        save_prefix=f"{mode}_",
    )


if __name__ == "__main__":
    save_data_dir = "seesaw/fakes/data/toys"

    plots_save_dir = "seesaw/fakes/plots/toys"
    os.makedirs(plots_save_dir, exist_ok=True)

    setup_logger()

    plt.style.use(hep.style.ATLAS)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = {
        "dataloder_config": {
            "batch_size": 1024,
            "num_workers": 24,
        },
        "model_config": {
            "hidden_dim": 512,
            "num_layers": 3,
            "batchnorm": True,
        },
        "training_config": {
            "train_split": 0.6,
            "val_split": 0.5,
            "device": device,
            "max_epochs": 10,
            "lr": 1e-3,
            "gamma": 1.0,
            "weight_decay": 1e-9,
            "reduction": "mean",
            "model_save_path": "seesaw/fakes/models/toys",
        },
        "plotting_config": {
            "pt_min": 10,
            "pt_max": 1000,
            "nbins": 100,
            "log_xscale": True,
            "log_yscale": True,
        },
    }

    logging.info("Loading toy data and MC samples")
    loose_data_X, tight_data_X, loose_mc_X, tight_mc_X = get_saved_data_mc(save_data_dir)

    train_num_den_nn(tight_data_X, tight_mc_X, plots_save_dir, mode="num", config=config)
    train_num_den_nn(loose_data_X, loose_mc_X, plots_save_dir, mode="den", config=config)
