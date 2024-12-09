"""Toy example: ratio training"""

import logging
import os

import hist
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import torch
from f9columnar.utils.helpers import load_yaml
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


def load_model(model_path, model_config):
    model = NNClassifier(
        input_dim=1,
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        act=model_config.get("act", "ReLU"),
        use_residuals=model_config.get("use_residuals", False),
        batchnorm=model_config["batchnorm"],
    )

    logging.info(f"Loading trained model weights from {model_path}")
    model.load_state_dict(torch.load(model_path, weights_only=True))

    return model


def train_ratio_nn(
    data_X,
    mc_X,
    plots_save_dir,
    num_den_config,
    ratio_config,
    mc_label=1.0,
    data_label=0.0,
    use_data=True,
    use_mc=False,
):
    if use_data and use_mc:
        raise ValueError("Select only one mode for training.")

    logging.info("[green]Starting training for ratio NN![/green]")

    dataloader_config = ratio_config["dataloader_config"]
    general_training_config = ratio_config["training_config"]

    if use_data:
        ratio_model_config = ratio_config["data_training"]["model_config"]
        training_config = ratio_config["data_training"]["training_config"]
    else:
        ratio_model_config = ratio_config["mc_training"]["model_config"]
        training_config = ratio_config["mc_training"]["training_config"]

    if use_data:
        X = data_X
        model_save_path = training_config["ratio_data_model_save_path"]
        save_prefix = "ratio_data_"
        logging.info("[yellow]Using data weights for training.[/yellow]")
    else:
        X = mc_X
        model_save_path = training_config["ratio_mc_model_save_path"]
        save_prefix = "ratio_mc_"
        logging.info("[yellow]Using MC weights for training.[/yellow]")

    train_dataloader, val_dataloader, _ = prepare_ratio_dataloaders(
        X,
        config=dataloader_config,
        train_split=general_training_config["train_split"],
        val_split=general_training_config["val_split"],
    )

    num_model_save_path = num_den_config["num_training"]["training_config"]["num_model_save_path"]
    den_model_save_path = num_den_config["den_training"]["training_config"]["den_model_save_path"]

    num_model = load_model(num_model_save_path, num_den_config["num_training"]["model_config"])
    den_model = load_model(den_model_save_path, num_den_config["den_training"]["model_config"])

    ratio_model = NNClassifier(
        input_dim=1,
        hidden_dim=ratio_model_config["hidden_dim"],
        num_layers=ratio_model_config["num_layers"],
        act=ratio_model_config.get("act", "ReLU"),
        use_residuals=ratio_model_config.get("use_residuals", False),
        batchnorm=ratio_model_config["batchnorm"],
    )

    ratio_model, history = train_ratio_model(
        ratio_model,
        num_model,
        den_model,
        train_dataloader,
        val_dataloader,
        config=training_config,
        device=general_training_config["device"],
        mc_label=mc_label,
        data_label=data_label,
        use_data_weights=True if use_data else False,
    )

    logging.info(f"Training done, saving model {model_save_path}")
    torch.save(ratio_model.state_dict(), model_save_path)

    plot_training_metrics(history, plots_save_dir, save_prefix=save_prefix)


def infer_ratio_nn(
    data_X,
    mc_X,
    plots_save_dir,
    config,
    save_paths,
    mc_label=1.0,
    data_label=0.0,
    use_data=True,
    use_mc=False,
):
    logging.info("[green]Starting inference for ratio NN![/green]")

    dataloader_config = config["dataloader_config"]
    general_training_config = config["training_config"]

    if use_data:
        ratio_data_model_config = config["data_training"]["model_config"]
        training_data_config = config["data_training"]["training_config"]

    if use_mc:
        ratio_mc_model_config = config["mc_training"]["model_config"]
        training_mc_config = config["mc_training"]["training_config"]

    closure_dataloader = prepare_closure_dataloaders(
        data_X=data_X,
        mc_X=mc_X,
        config=dataloader_config,
        mc_label=mc_label,
        data_label=data_label,
        include_lt=True,
    )

    ratio_data_model, ratio_mc_model = None, None

    if use_data:
        logging.info("[yellow]Using data weights for inference.[/yellow]")
        ratio_data_model_path = training_data_config["ratio_data_model_save_path"]
        ratio_data_model = load_model(ratio_data_model_path, ratio_data_model_config)

    if use_mc:
        logging.info("[yellow]Using MC weights for inference.[/yellow]")
        ratio_mc_model_path = training_mc_config["ratio_mc_model_save_path"]
        ratio_mc_model = load_model(ratio_mc_model_path, ratio_mc_model_config)

    ff_results = get_nn_fake_factor(
        closure_dataloader,
        general_training_config["device"],
        ratio_data_model=ratio_data_model,
        ratio_mc_model=ratio_mc_model,
        mc_label=mc_label,
        data_label=data_label,
    )

    plot_nn_density_ratio(ff_results, plots_save_dir, config)

    plot_variable_vs_density(
        plots_save_dir,
        config,
        save_paths,
        ratio_mc_model=ratio_mc_model,
        ratio_data_model=ratio_data_model,
    )

    plot_nn_fake_factor_closure(ff_results, plots_save_dir, config)


def get_nn_fake_factor(dataloader, device, ratio_data_model=None, ratio_mc_model=None, mc_label=1.0, data_label=0.0):
    if ratio_data_model is not None:
        ratio_data_model.to(device).eval()

    if ratio_mc_model is not None:
        ratio_mc_model.to(device).eval()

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
        loose_data_mc_mask = (y == mc_label) & (y_lt == 0.0)

        if ratio_data_model is not None and ratio_mc_model is not None:
            loose_data_nn_w = nn_reweight(ratio_data_model, X[loose_data_mask], to_numpy=True)
            loose_mc_nn_w = nn_reweight(ratio_mc_model, X[loose_data_mc_mask], to_numpy=True)
        elif ratio_data_model is not None and ratio_mc_model is None:
            loose_data_nn_w = nn_reweight(ratio_data_model, X[loose_data_mask], to_numpy=True)
            loose_mc_nn_w = nn_reweight(ratio_data_model, X[loose_data_mc_mask], to_numpy=True)
        elif ratio_data_model is None and ratio_mc_model is not None:
            loose_data_nn_w = nn_reweight(ratio_mc_model, X[loose_data_mask], to_numpy=True)
            loose_mc_nn_w = nn_reweight(ratio_mc_model, X[loose_data_mc_mask], to_numpy=True)
        else:
            raise ValueError("Invalid combination of models.")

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
        tight_mc_mask = (y == mc_label) & (y_lt == 1.0)

        results["tight_data"].append(X[tight_data_mask])
        results["tight_data_w"].append(w[tight_data_mask])
        results["tight_mc"].append(X[tight_mc_mask])
        results["tight_mc_w"].append(w[tight_mc_mask])

    for key in results.keys():
        results[key] = np.concatenate(results[key])

    return results


def plot_nn_density_ratio(results, plots_save_dir, config):
    inference_config = config["inference_config"]

    ff_data = results["loose_data_nn_w"]
    ff_mc = results["loose_mc_nn_w"]

    fig, ax = plt.subplots(figsize=(8, 7))

    nbins = inference_config["nbins"]

    plt.hist(ff_data, bins=nbins, histtype="step", label="Data", lw=2, density=True)
    plt.hist(ff_mc, bins=nbins, histtype="step", label="MC", lw=2, density=True)

    ax.set_xlabel("Density ratio (fake factors)")
    ax.set_ylabel("Probability density")

    ax.set_yscale("log")

    ax.legend()

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_density_ratio.pdf")


def plot_variable_vs_density(
    plots_save_dir,
    config,
    save_paths,
    ratio_mc_model=None,
    ratio_data_model=None,
    n_points=10**6,
):
    inference_config = config["inference_config"]
    device = config["training_config"]["device"]

    x_in = np.linspace(inference_config["pt_min"], inference_config["pt_max"], n_points)

    with torch.no_grad():
        x_in = torch.tensor(x_in, dtype=torch.float32).view(-1, 1).to(device)

        if ratio_mc_model is not None and ratio_data_model is not None:
            ratio_mc_model.eval().to(device)
            ratio_data_model.eval().to(device)

            y_pred_mc = nn_reweight(ratio_mc_model, x_in, to_numpy=True)
            y_pred_data = nn_reweight(ratio_data_model, x_in, to_numpy=True)

        elif ratio_mc_model is not None and ratio_data_model is None:
            ratio_mc_model = ratio_mc_model.eval().to(device)

            y_pred_mc = nn_reweight(ratio_mc_model, x_in, to_numpy=True)
            y_pred_data = nn_reweight(ratio_mc_model, x_in, to_numpy=True)

        elif ratio_mc_model is None and ratio_data_model is not None:
            ratio_data_model = ratio_data_model.eval().to(device)

            y_pred_mc = nn_reweight(ratio_data_model, x_in, to_numpy=True)
            y_pred_data = nn_reweight(ratio_data_model, x_in, to_numpy=True)

        else:
            raise ValueError("Invalid config.")

    fig, ax = plot_binned_fake_factor(
        save_paths,
        plots_save_dir,
        inference_config["pt_min"],
        inference_config["pt_max"],
        inference_config["nbins"],
        return_ax=True,
    )

    x_in = x_in.cpu().numpy()

    if ratio_mc_model is not None and ratio_data_model is not None:
        ax.plot(x_in, y_pred_mc, lw=2, label="NN MC")
        ax.plot(x_in, y_pred_data, lw=2, label="NN Data")
    elif ratio_mc_model is not None and ratio_data_model is None:
        ax.plot(x_in, y_pred_mc, lw=2, label="NN MC")
    elif ratio_mc_model is None and ratio_data_model is not None:
        ax.plot(x_in, y_pred_data, lw=2, label="NN Data")
    else:
        raise ValueError("Invalid config.")

    ax.set_xlabel(r"toy $p_{\mathrm{T}}$")
    ax.set_ylabel("Fake factor")

    ax.set_xscale("log")

    ax.legend()

    save_plot(fig, f"{plots_save_dir}/toy_variable_vs_density.pdf")


def plot_nn_fake_factor_closure(ff_results, plots_save_dir, config):
    inference_config = config["inference_config"]

    pt_min, pt_max, nbins = inference_config["pt_min"], inference_config["pt_max"], inference_config["nbins"]

    bins = np.logspace(np.log(pt_min), np.log(pt_max), nbins, base=np.e)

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

    if inference_config["log_xscale"]:
        ax.set_xscale("log")

    if inference_config["log_yscale"]:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0.0, tight_data_h.values().max() * 1.2)

    save_plot(fig, f"{plots_save_dir}/toy_hist_nn_fake_factor_closure.pdf")


if __name__ == "__main__":
    config = load_yaml("seesaw/fakes/toys/toy_config.yaml")

    setup_logger(config["min_logging_level"])

    save_paths = {"data": config["toy_dataset"]["save_data_path"], "mc": config["toy_dataset"]["save_mc_path"]}

    num_den_config = config["num_den_training"]
    ratio_config = config["ratio_training"]

    plots_save_dir = ratio_config["inference_config"]["dir"]
    os.makedirs(plots_save_dir, exist_ok=True)

    device = ratio_config["training_config"]["device"]

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"Using [green]{device}[/green]!" if device == "cuda" else f"Using [red]{device}[/red]!")
        ratio_config["training_config"]["device"] = device

    ratio_data_config = ratio_config["data_training"]
    ratio_mc_config = ratio_config["mc_training"]

    ratio_data_model_save_path = ratio_data_config["training_config"]["ratio_data_model_save_path"]
    ratio_mc_model_save_path = ratio_mc_config["training_config"]["ratio_mc_model_save_path"]

    use_data, use_mc = ratio_config["training_config"]["use_data"], ratio_config["training_config"]["use_mc"]

    if use_mc and use_data:
        os.makedirs(os.path.dirname(ratio_data_model_save_path), exist_ok=True)
        os.makedirs(os.path.dirname(ratio_mc_model_save_path), exist_ok=True)

        if os.path.exists(ratio_data_model_save_path) and os.path.exists(ratio_mc_model_save_path):
            inference = True
        else:
            logging.info("Training models for data and MC samples.")
            inference = False

    elif use_data and not use_mc:
        os.makedirs(os.path.dirname(ratio_data_model_save_path), exist_ok=True)

        if os.path.exists(ratio_data_model_save_path):
            inference = True
        else:
            logging.info("Training model for data samples.")
            inference = False

    elif use_mc and not use_data:
        use_mc = True

        os.makedirs(os.path.dirname(ratio_mc_model_save_path), exist_ok=True)

        if os.path.exists(ratio_mc_model_save_path):
            inference = True
        else:
            logging.info("Training model for MC samples.")
            inference = False

    else:
        raise ValueError("Invalid config.")

    data_label = config["toy_dataset"]["distributions"]["data"]["label"]
    mc_label = config["toy_dataset"]["distributions"]["mc"]["label"]

    logging.info("Loading toy data and MC samples.")
    data_X, mc_X = get_saved_data_mc(save_paths, split_by_label=False)

    plt.style.use(hep.style.ATLAS)

    modes = []
    if use_data:
        modes.append({"use_data": True, "use_mc": False})

    if use_mc:
        modes.append({"use_data": False, "use_mc": True})

    if not inference:
        for mode in modes:
            train_ratio_nn(
                data_X,
                mc_X,
                plots_save_dir,
                num_den_config,
                ratio_config,
                mc_label=mc_label,
                data_label=data_label,
                **mode,
            )

    infer_ratio_nn(
        data_X,
        mc_X,
        plots_save_dir=plots_save_dir,
        config=ratio_config,
        save_paths=save_paths,
        mc_label=mc_label,
        data_label=data_label,
        use_data=use_data,
        use_mc=use_mc,
    )
