"""Toy example: ratio training"""

import logging
import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.loggers import setup_logger
from plothist import plot_error_hist
from tqdm import tqdm

from seesaw.fakes.toys.make_dataset import get_saved_data_mc, plot_binned_fake_factor
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import (
    NNClassifier,
    nn_reweight,
    prepare_closure_dataloaders,
    prepare_ratio_dataloaders,
    train_ratio_model,
)


def get_nn_fake_factor(ratio_model, dataloader, device, data_label=0.0):
    ratio_model.to(device).eval()

    results = {
        "tight_data": [],
        "tight_data_w": [],
        "tight_mc": [],
        "tight_mc_w": [],
        "loose_data": [],
        "loose_data_w": [],
        "loose_mc": [],
        "loose_mc_w": [],
        "loose_data_nn_w": [],
        "loose_mc_nn_w": [],
    }

    for X, y, y_lt, w in tqdm(dataloader, leave=False, desc="Getting weights"):
        X = X.to(device)

        # loose
        loose_data_mask = (y == data_label) & (y_lt == 0.0)
        loose_data_mc_mask = (y != data_label) & (y_lt == 0.0)

        loose_data_nn_w = nn_reweight(ratio_model, X[loose_data_mask], to_numpy=True)
        loose_mc_nn_w = nn_reweight(ratio_model, X[loose_data_mc_mask], to_numpy=True)

        results["loose_data_nn_w"].append(loose_data_nn_w)
        results["loose_mc_nn_w"].append(loose_mc_nn_w)

        X = X.cpu().numpy().flatten()
        y = y.numpy()
        y_lt = y_lt.numpy()
        w = w.numpy()

        results["loose_data"].append(X[loose_data_mask])
        results["loose_data_w"].append(w[loose_data_mask])
        results["loose_mc"].append(X[loose_data_mc_mask])
        results["loose_mc_w"].append(w[loose_data_mc_mask])

        # tight
        tight_data_mask = (y == data_label) & (y_lt == 1.0)
        tight_mc_mask = (y != data_label) & (y_lt == 1.0)

        results["tight_data"].append(X[tight_data_mask])
        results["tight_data_w"].append(w[tight_data_mask])
        results["tight_mc"].append(X[tight_mc_mask])
        results["tight_mc_w"].append(w[tight_mc_mask])

    for key in results.keys():
        results[key] = np.concatenate(results[key])

    return results


def load_model(model_path, model_config):
    model = NNClassifier(
        input_dim=1,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        batchnorm=model_config["batchnorm"],
    )

    logging.info(f"Loading trained model weights from {model_path}")
    model.load_state_dict(torch.load(model_path, weights_only=True))

    return model


def train_ratio_nn(data_X, plots_save_dir, num_model_path, den_model_path, config):
    logging.info("[green]Starting training for ratio NN![/green]")

    dataloader_config = config["dataloder_config"]
    num_den_model_config = config["num_den_model_config"]
    ratio_model_config = config["ratio_model_config"]
    training_config = config["training_config"]

    train_dataloader, val_dataloader, _ = prepare_ratio_dataloaders(
        data_X=data_X,
        config=dataloader_config,
        train_split=training_config["train_split"],
        val_split=training_config["val_split"],
    )

    num_model = load_model(num_model_path, num_den_model_config)
    den_model = load_model(den_model_path, num_den_model_config)

    ratio_model = NNClassifier(
        input_dim=1,
        hidden_dim=ratio_model_config["hidden_dim"],
        num_layers=ratio_model_config["num_layers"],
        batchnorm=ratio_model_config["batchnorm"],
    )

    ratio_model, history = train_ratio_model(
        ratio_model,
        num_model,
        den_model,
        train_dataloader,
        val_dataloader,
        training_config,
    )

    model_save_path = f"{training_config['model_save_path']}/"
    model_save_name = os.path.join(model_save_path, "ratio_nn_model.pt")
    os.makedirs(model_save_path, exist_ok=True)

    logging.info(f"Training done, saving model {model_save_name}")
    torch.save(ratio_model.state_dict(), model_save_name)

    plot_training_metrics(history, plots_save_dir, save_prefix="ratio_")


def plot_nn_density_ratio(results, plots_save_dir, config):
    plotting_config = config["plotting_config"]

    ff_data = results["loose_data_nn_w"]
    ff_mc = results["loose_mc_nn_w"]

    fig, ax = plt.subplots(figsize=(8, 7))

    _, bins, _ = plt.hist(ff_data, bins=plotting_config["nbins"], histtype="step", label="Data", lw=2, density=True)
    plt.hist(ff_mc, bins=bins, histtype="step", label="MC", lw=2, density=True)

    ax.set_xlabel("Density ratio (fake factors)")
    ax.set_ylabel("Probability density")

    ax.set_yscale("log")

    ax.legend()

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_density_ratio.pdf")


def plot_variable_vs_density(plots_save_dir, config, ratio_model, save_data_dir, n_points=10**6):
    plotting_config = config["plotting_config"]
    device = config["training_config"]["device"]

    x_in = np.linspace(plotting_config["pt_min"], plotting_config["pt_max"], n_points)

    with torch.no_grad():
        ratio_model.eval().to(device)
        x_in = torch.tensor(x_in, dtype=torch.float32).view(-1, 1).to(device)
        y_pred = nn_reweight(ratio_model, x_in, to_numpy=True)

    fig, ax = plot_binned_fake_factor(
        save_data_dir,
        plots_save_dir,
        plotting_config["pt_min"],
        plotting_config["pt_max"],
        plotting_config["nbins"],
        return_ax=True,
    )

    ax.plot(x_in.cpu().numpy(), y_pred, lw=2, label="NN")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Fake factor")

    ax.set_xscale("log")
    ax.set_ylim(0.3, 0.7)

    ax.legend()

    save_plot(fig, f"{plots_save_dir}/toy_variable_vs_density.pdf")


def plot_nn_fake_factor_closure(ff_results, plots_save_dir, config):
    plotting_config = config["plotting_config"]

    bins = np.logspace(
        np.log(plotting_config["pt_min"]), np.log(plotting_config["pt_max"]), plotting_config["nbins"], base=np.e
    )

    tight_data = ff_results["tight_data"]
    tight_data_w = ff_results["tight_data_w"]
    tight_mc = ff_results["tight_mc"]
    tight_mc_w = ff_results["tight_mc_w"]

    loose_data = ff_results["loose_data"]
    loose_data_w = ff_results["loose_data_w"]
    loose_mc = ff_results["loose_mc"]
    loose_mc_w = ff_results["loose_mc_w"]

    ff_loose_data = ff_results["loose_data_nn_w"]
    ff_loose_mc = ff_results["loose_mc_nn_w"]

    loose_data_counts, _ = np.histogram(loose_data, bins=bins, weights=loose_data_w * ff_loose_data)
    loose_mc_counts, _ = np.histogram(loose_mc, bins=bins, weights=loose_mc_w * ff_loose_mc)

    fake_counts = loose_data_counts - loose_mc_counts

    tight_mc_h = hist.Hist(hist.axis.Variable(bins, name="tight_mc"), storage=hist.storage.Weight())
    tight_mc_h.fill(tight_mc, weight=tight_mc_w)

    tight_data_h = hist.Hist(hist.axis.Variable(bins, name="tight_data"), storage=hist.storage.Weight())
    tight_data_h.fill(tight_data, weight=tight_data_w)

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

    if plotting_config["log_xscale"]:
        ax.set_xscale("log")

    if plotting_config["log_yscale"]:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0.0, tight_data_h.values().max() * 1.2)

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_fake_factor_closure.pdf")


def infer_ratio_nn(data_X, mc_X, ratio_model_path, plots_save_dir, config, save_data_dir):
    logging.info("[green]Starting inference for ratio NN![/green]")

    dataloader_config = config["dataloder_config"]
    ratio_model_config = config["ratio_model_config"]
    training_config = config["training_config"]

    closure_dataloader = prepare_closure_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
        config=dataloader_config,
    )

    ratio_model = load_model(ratio_model_path, ratio_model_config)

    ff_results = get_nn_fake_factor(ratio_model, closure_dataloader, training_config["device"])

    plot_nn_density_ratio(ff_results, plots_save_dir, config)

    plot_variable_vs_density(plots_save_dir, config, ratio_model, save_data_dir)

    plot_nn_fake_factor_closure(ff_results, plots_save_dir, config)


if __name__ == "__main__":
    save_data_dir = "seesaw/fakes/data/toys"
    save_model_dir = "seesaw/fakes/models/toys"

    plots_save_dir = "seesaw/fakes/plots/toys"
    os.makedirs(plots_save_dir, exist_ok=True)

    setup_logger()

    plt.style.use(hep.style.ATLAS)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    inference = True

    config = {
        "dataloder_config": {
            "batch_size": 1024,
            "num_workers": 24,
        },
        "num_den_model_config": {
            "hidden_dim": 512,
            "num_layers": 3,
            "batchnorm": False,
        },
        "ratio_model_config": {
            "hidden_dim": 512,
            "num_layers": 4,
            "batchnorm": False,
        },
        "training_config": {
            "train_split": 0.6,
            "val_split": 0.5,
            "device": device,
            "max_epochs": 50,
            "lr": 3e-4,
            "gamma": 1.0,
            "weight_decay": 1e-7,
            "model_save_path": save_model_dir,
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
    data_X, mc_X = get_saved_data_mc(save_data_dir, split_by_label=False)

    if not inference:
        train_ratio_nn(
            data_X,
            plots_save_dir,
            num_model_path=f"{save_model_dir}/num_nn_model.pt",
            den_model_path=f"{save_model_dir}/den_nn_model.pt",
            config=config,
        )
    else:
        infer_ratio_nn(
            data_X,
            mc_X,
            ratio_model_path=f"{save_model_dir}/ratio_nn_model.pt",
            plots_save_dir=plots_save_dir,
            config=config,
            save_data_dir=save_data_dir,
        )
