"""Toy example: numerator/denominator training"""

import logging
import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.helpers import load_yaml
from f9columnar.utils.loggers import setup_logger
from tqdm import tqdm
from uncertainties import unumpy as unp

from seesaw.fakes.toys.make_dataset import get_saved_data_mc
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import (
    NNClassifier,
    get_num_den_weights,
    prepare_closure_dataloaders,
    prepare_subtraction_dataloaders,
    train_subtraction_model,
)


def train_num_den_nn(data_X, mc_X, plots_save_dir, mode, config, mc_label=1.0, data_label=0.0):
    if mode not in ["num", "den"]:
        raise ValueError("Mode should be either 'num' or 'den'")

    logging.info(f"[green]Starting training for {mode} NN![/green]")

    dataloader_config = config["dataloader_config"]
    general_training_config = config["training_config"]

    if mode == "num":
        model_config = config["num_training"]["model_config"]
        training_config = config["num_training"]["training_config"]
    else:
        model_config = config["den_training"]["model_config"]
        training_config = config["den_training"]["training_config"]

    data, data_w = data_X[:, 0], data_X[:, 1]
    mc, mc_w = mc_X[:, 0], mc_X[:, 1]

    plot_training_inputs(data, data_w, mc, mc_w, plots_save_dir, config, save_prefix=f"{mode}_", logy=True)

    train_dataloader, val_dataloader, _ = prepare_subtraction_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
        config=dataloader_config,
        mc_label=mc_label,
        data_label=data_label,
        train_split=general_training_config["train_split"],
        val_split=general_training_config["val_split"],
    )

    model = NNClassifier(
        input_dim=1,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        act=model_config.get("act", "ReLU"),
        use_residuals=model_config.get("use_residuals", False),
        batchnorm=model_config["batchnorm"],
    )

    device = general_training_config["device"]
    model, history = train_subtraction_model(model, train_dataloader, val_dataloader, training_config, device)

    if mode == "num":
        model_save_path = training_config["num_model_save_path"]
    else:
        model_save_path = training_config["den_model_save_path"]

    logging.info(f"Training done, saving model {model_save_path}")
    torch.save(model.state_dict(), model_save_path)

    plot_training_metrics(history, plots_save_dir, save_prefix=f"{mode}_")


def infer_den_num_nn(
    data_X,
    mc_X,
    model_path,
    plots_save_dir,
    mode,
    config,
    mc_label=1.0,
    data_label=0.0,
):
    if mode not in ["num", "den"]:
        raise ValueError("Mode should be either 'num' or 'den'")

    logging.info(f"[green]Starting inference for {mode} NN![/green]")

    dataloader_config = config["dataloader_config"]
    inference_config = config["inference_config"]
    general_training_config = config["training_config"]

    if mode == "num":
        model_config = config["num_training"]["model_config"]
    else:
        model_config = config["den_training"]["model_config"]

    closure_dataloader = prepare_closure_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
        config=dataloader_config,
        mc_label=mc_label,
        data_label=data_label,
        include_lt=False,
    )

    model = NNClassifier(
        input_dim=1,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        act=model_config.get("act", "ReLU"),
        use_residuals=model_config.get("use_residuals", False),
        batchnorm=model_config["batchnorm"],
    )

    device = general_training_config["device"]

    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval().to(device)

    reweighted_dct = get_nn_reweighted(
        model,
        closure_dataloader,
        device=device,
        mc_label=mc_label,
        data_label=data_label,
        use_data_weights=inference_config["use_data_weights"],
    )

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
        config,
        use_data_weights=inference_config["use_data_weights"],
        log_yscale=inference_config["log_yscale"],
        save_prefix=f"{mode}_",
    )

    plot_reweighted_outputs(
        test_mc,
        test_data,
        test_mc_w,
        test_data_w,
        test_nn_w,
        pt_min=inference_config["pt_min"],
        pt_max=inference_config["pt_max"],
        nbins=inference_config["nbins"],
        save_dir=plots_save_dir,
        use_data_weights=inference_config["use_data_weights"],
        log_xscale=inference_config["log_xscale"],
        log_yscale=inference_config["log_yscale"],
        save_prefix=f"{mode}_",
    )


def get_nn_reweighted(model, dataloader, device, mc_label=1.0, data_label=0.0, use_data_weights=True):
    model.to(device).eval()

    results = {"data": [], "mc": [], "data_weights": [], "mc_weights": [], "nn_weights": []}

    for X, y, w in tqdm(dataloader, leave=False, desc="Getting weights", total=len(dataloader)):
        X = X.to(device)

        mc_mask = y == mc_label
        X_mc, w_mc = X[mc_mask], w[mc_mask]

        data_mask = y == data_label
        X_data, w_data = X[data_mask], w[data_mask]

        if use_data_weights:
            model_w = get_num_den_weights(model, X_data, is_data=True, mc_label=mc_label, data_label=data_label)
        else:
            model_w = get_num_den_weights(model, X_mc, is_data=False, mc_label=mc_label, data_label=data_label)

        results["mc"].append(X_mc.flatten().cpu().numpy())
        results["mc_weights"].append(w_mc.numpy())
        results["nn_weights"].append(model_w)

        results["data"].append(X_data.flatten().cpu().numpy())
        results["data_weights"].append(w_data.numpy())

    for key, value in results.items():
        results[key] = np.concatenate(value)

    return results


def plot_training_inputs(data, data_w, mc, mc_w, save_dir, config, save_prefix="", logy=True):
    fig, ax = plt.subplots(figsize=(8, 7))

    nbins = config["inference_config"]["nbins"]

    ax.hist(data, weights=data_w, bins=nbins, histtype="step", label="Data", lw=2, color="black")
    ax.hist(mc, weights=mc_w, bins=nbins, histtype="step", label="MC", lw=2, color="blue")

    if logy:
        ax.set_yscale("log")

    ax.set_xlabel("Toy variable")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/{save_prefix}training_input_mc_data.pdf")

    fig, axs = plt.subplots(1, 2, figsize=(18, 7))

    axs[0].hist(data_w, bins=nbins, histtype="step", label="Data", lw=2, color="black")
    axs[1].hist(mc_w, bins=nbins, histtype="step", label="MC", lw=2, color="blue")

    for ax in axs:
        if logy:
            ax.set_yscale("log")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.legend()

    save_plot(fig, f"{save_dir}/{save_prefix}training_input_weights.pdf")


def plot_all_weights(mc_w, data_w, nn_w, save_dir, config, use_data_weights=True, log_yscale=True, save_prefix=""):
    fig, axs = plt.subplots(2, 2, figsize=(18, 16))
    axs = axs.flatten()

    nbins = config["inference_config"]["nbins"]

    axs[0].hist(data_w, bins=nbins, histtype="step", label="Data weights", lw=2, color="black")
    axs[1].hist(mc_w, bins=nbins, histtype="step", label="MC weights", lw=2, color="blue")
    axs[2].hist(nn_w, bins=nbins, histtype="step", label="NN weights", lw=2, color="green")

    if use_data_weights:
        w = nn_w * data_w
    else:
        w = nn_w * mc_w

    axs[3].hist(w, bins=nbins, histtype="step", label="Reweighted data weights", lw=2, color="red")

    for ax in axs:
        if log_yscale:
            ax.set_yscale("log")

        ax.set_xlabel("Weights")
        ax.set_ylabel("Events")
        ax.legend()

    save_str = f"{save_dir}/{save_prefix}all_weights"

    if use_data_weights:
        save_str += "_data"
    else:
        save_str += "_mc"

    save_plot(fig, f"{save_str}.pdf")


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
    use_data_weights=True,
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
    reweighted_h = hist.Hist(hist.axis.Variable(bins, name="mc_reweighted"), storage=hist.storage.Weight())

    mc_h.fill(mc, weight=mc_weights)
    data_h.fill(data, weight=data_weights)

    if use_data_weights:
        reweighted_w = nn_weights * data_weights
        reweighted_h.fill(data, weight=reweighted_w)
    else:
        reweighted_w = nn_weights * mc_weights
        reweighted_h.fill(mc, weight=reweighted_w)

    mc_h_unp = unp.uarray(mc_h.values(), np.sqrt(mc_h.variances()))
    data_h_unp = unp.uarray(data_h.values(), np.sqrt(data_h.variances()))
    sub_h_unp = data_h_unp - mc_h_unp

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [data_h, mc_h, reweighted_h],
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

    save_str = f"{save_dir}/{save_prefix}nn_reweighted"

    if use_data_weights:
        save_str += "_data"
    else:
        save_str += "_mc"

    if log_xscale:
        save_str += "_log"

    save_plot(fig, f"{save_str}.pdf")


if __name__ == "__main__":
    config = load_yaml("seesaw/fakes/toys/toy_config.yaml")

    setup_logger(config["min_logging_level"])

    save_paths = {"data": config["toy_dataset"]["save_data_path"], "mc": config["toy_dataset"]["save_mc_path"]}

    num_den_config = config["num_den_training"]

    plots_save_dir = num_den_config["inference_config"]["dir"]
    os.makedirs(plots_save_dir, exist_ok=True)

    device = num_den_config["training_config"]["device"]

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"Using [green]{device}[/green]!" if device == "cuda" else f"Using [red]{device}[/red]!")
        num_den_config["training_config"]["device"] = device

    num_config, den_config = num_den_config["num_training"], num_den_config["den_training"]

    num_model_save_path = num_config["training_config"]["num_model_save_path"]
    den_model_save_path = den_config["training_config"]["den_model_save_path"]

    os.makedirs(os.path.dirname(num_model_save_path), exist_ok=True)
    os.makedirs(os.path.dirname(den_model_save_path), exist_ok=True)

    if os.path.exists(num_model_save_path) and os.path.exists(den_model_save_path):
        logging.info("Models already trained, skipping to inference.")
        inference = True
    else:
        inference = False

    data_label = config["toy_dataset"]["distributions"]["data"]["label"]
    mc_label = config["toy_dataset"]["distributions"]["mc"]["label"]

    logging.info("Loading toy data and MC samples")
    loose_data_X, tight_data_X, loose_mc_X, tight_mc_X = get_saved_data_mc(save_paths)

    plt.style.use(hep.style.ATLAS)

    if not inference:
        for mode in ["num", "den"]:
            train_num_den_nn(
                tight_data_X if mode == "num" else loose_data_X,
                tight_mc_X if mode == "num" else loose_mc_X,
                plots_save_dir,
                mode=mode,
                config=num_den_config,
                mc_label=mc_label,
                data_label=data_label,
            )

    for mode in ["num", "den"]:
        infer_den_num_nn(
            tight_data_X if mode == "num" else loose_data_X,
            tight_mc_X if mode == "num" else loose_mc_X,
            num_model_save_path if mode == "num" else den_model_save_path,
            plots_save_dir,
            mode=mode,
            config=num_den_config,
            mc_label=mc_label,
            data_label=data_label,
        )
