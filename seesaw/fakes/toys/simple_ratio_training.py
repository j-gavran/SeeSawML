"""This script shows how the density ratio can shift the normal distribution of the numerator and denominator samples."""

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

from seesaw.fakes.toys.plotting import plot_training_metrics, save_plot
from seesaw.fakes.toys.training import (
    BinaryAccuracy,
    DataLoader,
    NNClassifier,
    WeightsDataset,
    get_splits,
    nn_reweight,
    ratio_loss,
)


def plot_input_data(num, den, num_w, den_w, bins, save_dir):
    num_h = hist.Hist(hist.axis.Variable(bins, name="num"), storage=hist.storage.Weight())
    den_h = hist.Hist(hist.axis.Variable(bins, name="den"), storage=hist.storage.Weight())

    num_h.fill(num, weight=num_w)
    den_h.fill(den, weight=den_w)

    fig, ax = plt.subplots(figsize=(8, 7))

    hep.histplot(
        [num_h, den_h],
        ax=ax,
        stack=False,
        histtype="step",
        color=["black", "blue"],
        label=["Numerator", "Denominator"],
    )

    ax.set_xlabel("Toy variable")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/simple_input_data_distributions.pdf")


def prepare_simple_ratio_dataloaders(
    num, den, num_weights, den_weights, config, num_label=1.0, den_label=0.0, train_split=0.6, val_split=0.5
):
    X = np.concatenate([num, den])
    y = np.concatenate([num_label * np.ones(len(num)), den_label * np.ones(len(den))])

    w = np.concatenate([num_weights, den_weights])

    train_idx, val_idx, test_idx = get_splits(len(X), train_split, val_split, shuffle=True)

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    w_train, w_val, w_test = w[train_idx], w[val_idx], w[test_idx]

    logging.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}, Testing samples: {len(X_test)}")

    X_train = X_train.reshape(-1, 1)
    X_val = X_val.reshape(-1, 1)
    X_test = X_test.reshape(-1, 1)

    train_dataset = WeightsDataset(X_train, y_train, w_train)
    val_dataset = WeightsDataset(X_val, y_val, w_val)
    test_dataset = WeightsDataset(X_test, y_test, w_test)

    train_dataloader = DataLoader(train_dataset, **config)
    val_dataloader = DataLoader(val_dataset, **config)
    test_dataloader = DataLoader(test_dataset, **config)

    return train_dataloader, val_dataloader, test_dataloader


def train_simple_ratio_model(model, train_dataloader, val_dataloader, config):
    device, max_epochs = config["device"], config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)
    reduction = config.get("reduction", "mean")

    loss_func = ratio_loss

    if reduction not in ["mean", "sum", None]:
        raise ValueError(f"Invalid reduction: {reduction}")

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    loss = torch.Tensor([0.0])
    acc_metric = BinaryAccuracy().to(device)
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(max_epochs):
        # training #
        model.train()
        train_loss, train_accuracy = [], []
        for X, y, w in tqdm(train_dataloader, leave=False, desc=f"Epoch {epoch + 1}: training loss={loss.item():.2e}"):
            X, y, w = X.to(device), y.to(device), w.to(device)

            optimizer.zero_grad()

            predictions = model(X)
            predictions = predictions.flatten()
            loss = loss_func(predictions, y, w, reduction=reduction)

            loss.backward()
            optimizer.step()

            train_accuracy.append(acc_metric(predictions, y).item())
            train_loss.append(loss.item())

        scheduler.step()

        history["train_loss"].append(np.mean(train_loss))
        history["train_accuracy"].append(np.mean(train_accuracy))

        # validation #
        model.eval()
        val_loss, val_accuracy = [], []
        for X, y, w in tqdm(val_dataloader, leave=False, desc=f"Epoch {epoch + 1}: validation loss={loss.item():.2e}"):
            X, y, w = X.to(device), y.to(device), w.to(device)

            with torch.no_grad():
                predictions = model(X)
                predictions = predictions.flatten()
                loss = loss_func(predictions, y, w, reduction=reduction)

            val_accuracy.append(acc_metric(predictions, y).item())
            val_loss.append(loss.item())

        history["val_loss"].append(np.mean(val_loss))
        history["val_accuracy"].append(np.mean(val_accuracy))

    for key, metric in history.items():
        history[key] = np.array(metric)

    return model, history


def get_nn_ratio(model, dataloader, device, num_label=1.0, den_label=0.0):
    model.eval()

    ratios = {"num": [], "num_weights": [], "den": [], "den_weights": [], "nn_num_weights": [], "nn_den_weights": []}

    for X, y, w in tqdm(dataloader, leave=False, desc="Getting ratio", total=len(dataloader)):
        X = X.to(device)

        num_mask = y == num_label
        X_num, w_num = X[num_mask], w[num_mask]

        den_mask = y == den_label
        X_den, w_den = X[den_mask], w[den_mask]

        model_w_num = nn_reweight(model, X_num, to_numpy=True)
        model_w_den = nn_reweight(model, X_den, to_numpy=True)

        ratios["nn_num_weights"].append(model_w_num)
        ratios["nn_den_weights"].append(model_w_den)

        ratios["num"].append(X_num.flatten().cpu().numpy())
        ratios["num_weights"].append(w_num.numpy())

        ratios["den"].append(X_den.flatten().cpu().numpy())
        ratios["den_weights"].append(w_den.numpy())

    for key, value in ratios.items():
        ratios[key] = np.concatenate(value)

    return ratios


def plot_nn_ratio(num, num_w, den, den_w, num_nn_w, den_nn_w, bins, save_dir, log_xscale=False, log_yscale=False):
    min_dim = min(len(num), len(den))

    num, num_w = num[:min_dim], num_w[:min_dim]
    den, den_w = den[:min_dim], den_w[:min_dim]
    num_nn_w, den_nn_w = num_nn_w[:min_dim], den_nn_w[:min_dim]

    fig, axs = plt.subplots(1, 2, figsize=(16, 7))

    axs[0].hist(num_nn_w, bins=100, histtype="step", color="red", label="Den. NN weights")
    axs[1].hist(den_nn_w, bins=100, histtype="step", color="blue", label="Num. NN weights")

    for ax in axs:
        ax.legend()
        ax.set_xlabel("NN ratio")
        ax.set_ylabel("Events")

        ax.set_yscale("log")

    save_plot(fig, f"{save_dir}/simple_nn_ratio_hist.pdf")

    num_reweighted_h = hist.Hist(hist.axis.Variable(bins, name="num_nn"), storage=hist.storage.Weight())
    num_reweighted_h.fill(num, weight=num_w / num_nn_w)  # becomes denominator

    den_reweighted_h = hist.Hist(hist.axis.Variable(bins, name="den_nn"), storage=hist.storage.Weight())
    den_reweighted_h.fill(den, weight=den_w * den_nn_w)  # becomes numerator

    num_h = hist.Hist(hist.axis.Variable(bins, name="num"), storage=hist.storage.Weight())
    num_h.fill(num, weight=num_w)

    den_h = hist.Hist(hist.axis.Variable(bins, name="den"), storage=hist.storage.Weight())
    den_h.fill(den, weight=den_w)

    fig, ax = plt.subplots(figsize=(8, 7))

    plot_error_hist(den_reweighted_h, ax=ax, label="Denominator * Ratio")
    plot_error_hist(num_reweighted_h, ax=ax, label="Numerator / Ratio")

    plot_error_hist(den_h, ax=ax, label="Denominator")
    plot_error_hist(num_h, ax=ax, label="Numerator")

    fakes_num_h = hist.Hist(hist.axis.Variable(bins, name="fakes_num"), storage=hist.storage.Weight())
    fakes_num_h.fill(num, weight=num_w - num_w / num_nn_w)

    hep.histplot(
        [den_h, fakes_num_h],
        ax=ax,
        stack=True,
        histtype="fill",
        color=["C1", "C0"],
        alpha=0.4,
        label=["Denominator", "Fakes"],
        lw=2,
    )

    if log_xscale:
        ax.set_xscale("log")

    if log_yscale:
        ax.set_yscale("log")

    ax.set_ylim(0.0, num_h.values().max() * 1.2)

    ax.set_xlabel("Toy variable")
    ax.set_ylabel("Events")
    ax.legend()

    save_plot(fig, f"{save_dir}/simple_nn_ratio_reweighted.pdf")

    ff = num_w - num_w / num_nn_w

    plt.hist(ff, bins=100, histtype="step", color="black", label="FF")
    plt.hist(num_w, bins=100, histtype="step", color="blue", label="Num. weights")
    plt.hist(num_nn_w, bins=100, histtype="step", color="red", label="NN num. weights")

    plt.xlabel("Toy variable")
    plt.ylabel("Events")

    plt.legend()

    save_plot(plt.gcf(), f"{save_dir}/simple_nn_ratio_ff.pdf")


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
            "max_epochs": 10,
            "lr": 1e-3,
            "gamma": 1.0,
            "weight_decay": 1e-6,
            "loss_type": "ratio",
            "reduction": "mean",
        },
    }

    N_num, N_den = 100_000, 100_000

    num = np.random.normal(loc=0.0, scale=1.0, size=N_num)
    den = np.random.normal(loc=0.0, scale=1.0, size=N_den)

    num_w = np.random.normal(loc=3.0, scale=0.1, size=N_num)
    den_w = np.random.normal(loc=1.0, scale=0.1, size=N_den)

    bins = np.linspace(-5, 5, 100)

    plot_input_data(num, den, num_w, den_w, bins=bins, save_dir=save_dir)

    train_dataloader, val_dataloader, test_dataloader = prepare_simple_ratio_dataloaders(
        num, den, num_w, den_w, config["dataloder_config"]
    )

    model = NNClassifier(input_dim=1, hidden_dim=512, num_layers=3, batchnorm=True)

    model, history = train_simple_ratio_model(
        model,
        train_dataloader,
        val_dataloader,
        config["training_config"],
    )

    plot_training_metrics(history, save_dir, save_prefix="simple_ratio_")

    ratios = get_nn_ratio(model, test_dataloader, device)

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
        bins=bins,
        save_dir=save_dir,
        log_xscale=False,
        log_yscale=False,
    )
