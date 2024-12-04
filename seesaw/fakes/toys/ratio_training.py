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

from seesaw.fakes.toys.make_dataset import get_saved_data_mc
from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import NNClassifier, nn_reweight, prepare_ratio_dataloaders, train_ratio_model


def get_nn_fake_factors(ratio_model, dataloader, device, data_label=0.0):
    ratio_model.to(device).eval()

    results = {
        "tight": {"data": [], "mc": [], "data_w": [], "mc_w": [], "data_nn_w": [], "mc_nn_w": []},
        "loose": {"data": [], "mc": [], "data_w": [], "mc_w": [], "data_nn_w": [], "mc_nn_w": []},
    }

    for X, y, y_lt, w in tqdm(dataloader, leave=False, desc="Getting weights"):
        X = X.to(device)

        # density ratio
        nn_w = nn_reweight(ratio_model, X, to_numpy=True)

        X = X.cpu().numpy().flatten()
        y = y.numpy()
        y_lt = y_lt.numpy()
        w = w.numpy()

        # tight
        data_tight_mask = (y == data_label) & (y_lt == 1.0)
        mc_tight_mask = (y != data_label) & (y_lt == 1.0)

        results["tight"]["data"].append(X[data_tight_mask])
        results["tight"]["mc"].append(X[mc_tight_mask])
        results["tight"]["data_w"].append(w[data_tight_mask])
        results["tight"]["mc_w"].append(w[mc_tight_mask])
        results["tight"]["data_nn_w"].append(nn_w[data_tight_mask])
        results["tight"]["mc_nn_w"].append(nn_w[mc_tight_mask])

        # loose
        data_loose_mask = (y == data_label) & (y_lt == 0.0)
        mc_loose_mask = (y != data_label) & (y_lt == 0.0)

        results["loose"]["data"].append(X[data_loose_mask])
        results["loose"]["mc"].append(X[mc_loose_mask])
        results["loose"]["data_w"].append(w[data_loose_mask])
        results["loose"]["mc_w"].append(w[mc_loose_mask])
        results["loose"]["data_nn_w"].append(nn_w[data_loose_mask])
        results["loose"]["mc_nn_w"].append(nn_w[mc_loose_mask])

    for key in results.keys():
        for subkey in results[key].keys():
            results[key][subkey] = np.concatenate(results[key][subkey])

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


def train_ratio_nn(data_X, mc_X, plots_save_dir, num_model_path, den_model_path, config):
    logging.info("[green]Starting training for ratio NN![/green]")

    dataloader_config = config["dataloder_config"]
    num_den_model_config = config["num_den_model_config"]
    ratio_model_config = config["ratio_model_config"]
    training_config = config["training_config"]

    train_dataloader, val_dataloader, _ = prepare_ratio_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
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

    loose_data_ff = results["loose"]["data_nn_w"]
    loose_mc_ff = results["loose"]["mc_nn_w"]

    tight_data_ff = results["tight"]["data_nn_w"]
    tight_mc_ff = results["tight"]["mc_nn_w"]

    fig, ax = plt.subplots(figsize=(8, 7))

    plt.hist(loose_data_ff, bins=plotting_config["nbins"], histtype="step", label="Loose data")
    plt.hist(loose_mc_ff, bins=plotting_config["nbins"], histtype="step", label="Loose MC")

    plt.hist(tight_data_ff, bins=plotting_config["nbins"], histtype="step", label="Tight data")
    plt.hist(tight_mc_ff, bins=plotting_config["nbins"], histtype="step", label="Tight MC")

    ax.set_xlabel("Density ratio")
    ax.set_ylabel("Events")

    ax.set_yscale("log")

    ax.legend()

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_density_ratio.pdf")


def plot_nn_fake_factor(results, plots_save_dir, config):
    plotting_config = config["plotting_config"]

    bins = np.logspace(
        np.log(plotting_config["pt_min"]), np.log(plotting_config["pt_max"]), plotting_config["nbins"], base=np.e
    )

    tight_data = results["tight"]["data"]
    tight_mc = results["tight"]["mc"]
    tight_data_w = results["tight"]["data_w"]
    tight_mc_w = results["tight"]["mc_w"]

    loose_data = results["loose"]["data"]
    loose_mc = results["loose"]["mc"]
    loose_data_w = results["loose"]["data_w"]
    loose_mc_w = results["loose"]["mc_w"]
    loose_data_ff = results["loose"]["data_nn_w"]
    loose_mc_ff = results["loose"]["mc_nn_w"]

    loose_data_h, _ = np.histogram(loose_data, bins=bins, weights=loose_data_w * loose_data_ff)
    loose_mc_h, _ = np.histogram(loose_mc, bins=bins, weights=loose_mc_w * loose_mc_ff)

    fake_counts = loose_data_h - loose_mc_h

    tight_mc_h = hist.Hist(hist.axis.Variable(bins, name="tight_mc"), storage=hist.storage.Weight())
    tight_data_h = hist.Hist(hist.axis.Variable(bins, name="tight_data"), storage=hist.storage.Weight())

    tight_data_h.fill(tight_data, weight=tight_data_w)
    tight_mc_h.fill(tight_mc, weight=tight_mc_w)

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

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_fake_factor_closure.pdf")


def infer_ratio_nn(data_X, mc_X, ratio_model_path, plots_save_dir, config):
    logging.info("[green]Starting inference for ratio NN![/green]")

    dataloader_config = config["dataloder_config"]
    ratio_model_config = config["ratio_model_config"]
    training_config = config["training_config"]

    _, _, test_dataloader = prepare_ratio_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
        config=dataloader_config,
        train_split=training_config["train_split"],
        val_split=training_config["val_split"],
    )

    ratio_model = load_model(ratio_model_path, ratio_model_config)
    results = get_nn_fake_factors(ratio_model, test_dataloader, training_config["device"])

    plot_nn_density_ratio(results, plots_save_dir, config)

    plot_nn_fake_factor(results, plots_save_dir, config)


if __name__ == "__main__":
    save_data_dir = "seesaw/fakes/data/toys"
    save_model_dir = "seesaw/fakes/models/toys"

    plots_save_dir = "seesaw/fakes/plots/toys"
    os.makedirs(plots_save_dir, exist_ok=True)

    setup_logger()

    plt.style.use(hep.style.ATLAS)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    inference = False

    config = {
        "dataloder_config": {
            "batch_size": 1024,
            "num_workers": 24,
        },
        "num_den_model_config": {
            "hidden_dim": 512,
            "num_layers": 3,
            "batchnorm": True,
        },
        "ratio_model_config": {
            "hidden_dim": 512,
            "num_layers": 3,
            "batchnorm": True,
        },
        "training_config": {
            "train_split": 0.6,
            "val_split": 0.5,
            "device": device,
            "max_epochs": 5,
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
    data_X, mc_X = get_saved_data_mc(save_data_dir, split_by_label=False)

    if not inference:
        train_ratio_nn(
            data_X,
            mc_X,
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
        )
