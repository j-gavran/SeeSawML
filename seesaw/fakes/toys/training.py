"""Background estimation on the toy example with NN training."""

import logging

import numpy as np
import torch
from f9ml.data_utils.data_modules import get_splits
from f9ml.nn.mlp import BasicMLP
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import BinaryAccuracy
from tqdm import tqdm


class WeightsDataset(Dataset):
    """Dataset for keeping features, data/mc labels, and weights for training."""

    def __init__(self, X, y, w):
        self.X = torch.tensor(X, dtype=torch.float32)  # features
        self.y = torch.tensor(y, dtype=torch.float32)  # labels
        self.w = torch.tensor(w, dtype=torch.float32)  # weights

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


class LTWeightsDataset(Dataset):
    """Dataset for keeping features, data/mc labels, tight/loose labels and weights for training."""

    def __init__(self, X, y, y_lt, w):
        self.X = torch.tensor(X, dtype=torch.float32)  # features
        self.y = torch.tensor(y, dtype=torch.float32)  # data/mc labels
        self.y_lt = torch.tensor(y_lt, dtype=torch.float32)  # loose/tight labels
        self.w = torch.tensor(w, dtype=torch.float32)  # weights

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.y_lt[idx], self.w[idx]


class NNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, **kwargs):
        super().__init__()
        layers = [input_dim] + [hidden_dim] * num_layers + [1]
        self.model = BasicMLP(layers, act="ReLU", act_out="Sigmoid", **kwargs)

    def forward(self, x):
        return self.model(x)


def nn_reweight(model, events, to_numpy=True):
    """Neural network estimated density ratio of the two classes/samples."""
    with torch.no_grad():
        f = model(events)
        weights = f / (1.0 - f)

    if to_numpy:
        weights = weights.cpu().numpy()
        return np.squeeze(np.nan_to_num(weights))
    else:
        return weights


def subtraction_loss(x, y, w, reduction="mean", eps=1e-12):
    x = torch.clamp(x, eps, 1 - eps)

    loss = (1 - y) * torch.log(x) + y * torch.log(x) + (1 - y) * torch.log(1 - x)
    loss = -w * loss

    if reduction is None:
        return loss
    elif reduction == "mean":
        return torch.mean(loss)
    elif reduction == "sum":
        return torch.sum(loss)
    else:
        raise ValueError(f"Invalid reduction: {reduction}")


def ratio_loss(x, y, w, reduction="mean", eps=1e-12):
    x = torch.clamp(x, eps, 1 - eps)

    loss = y * torch.log(x) + (1 - y) * torch.log(1 - x)
    loss = -w * loss

    if reduction is None:
        return loss
    elif reduction == "mean":
        return torch.mean(loss)
    elif reduction == "sum":
        return torch.sum(loss)
    else:
        raise ValueError(f"Invalid reduction: {reduction}")


def prepare_subtraction_dataloaders(
    data_X, mc_X, config, mc_label=1.0, data_label=0.0, train_split=0.6, val_split=0.5, random_seed=1
):
    """Prepares training, validation and testing dataloaders for subtraction training."""

    data, mc = data_X[:, 0], mc_X[:, 0]
    data_weights, mc_weights = data_X[:, 1], mc_X[:, 1]

    X = np.concatenate([mc, data])
    y = np.concatenate([mc_label * np.ones(len(mc)), data_label * np.ones(len(data))])

    w = np.concatenate([-mc_weights, data_weights])

    if random_seed is not None:
        np.random.seed(random_seed)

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


def prepare_ratio_dataloaders(
    data_X, mc_X, config, mc_label=1.0, data_label=0.0, train_split=0.6, val_split=0.5, random_seed=1
):
    """Prepares training, validation and testing dataloaders for ratio training."""

    data, mc = data_X[:, 0], mc_X[:, 0]
    data_weights, mc_weights = data_X[:, 1], mc_X[:, 1]
    data_lt_labels, mc_lt_labels = data_X[:, 2], mc_X[:, 2]

    X = np.concatenate([mc, data])

    y = np.concatenate([mc_label * np.ones(len(mc)), data_label * np.ones(len(data))])
    y_lt = np.concatenate([mc_lt_labels, data_lt_labels])

    w = np.concatenate([mc_weights, data_weights])

    if random_seed is not None:
        np.random.seed(random_seed)

    train_idx, val_idx, test_idx = get_splits(len(X), train_split, val_split, shuffle=True)

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    y_lt_train, y_lt_val, y_lt_test = y_lt[train_idx], y_lt[val_idx], y_lt[test_idx]
    w_train, w_val, w_test = w[train_idx], w[val_idx], w[test_idx]

    logging.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}, Testing samples: {len(X_test)}")

    X_train = X_train.reshape(-1, 1)
    X_val = X_val.reshape(-1, 1)
    X_test = X_test.reshape(-1, 1)

    train_dataset = LTWeightsDataset(X_train, y_train, y_lt_train, w_train)
    val_dataset = LTWeightsDataset(X_val, y_val, y_lt_val, w_val)
    test_dataset = LTWeightsDataset(X_test, y_test, y_lt_test, w_test)

    train_dataloader = DataLoader(train_dataset, **config)
    val_dataloader = DataLoader(val_dataset, **config)
    test_dataloader = DataLoader(test_dataset, **config)

    return train_dataloader, val_dataloader, test_dataloader


def train_subtraction_model(model, train_dataloader, val_dataloader, config):
    """Train the model using the subtraction loss."""

    device, max_epochs = config["device"], config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)
    reduction = config.get("reduction", "mean")

    loss_func = subtraction_loss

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


def train_ratio_model(
    ratio_model,
    num_model,
    den_model,
    train_dataloader,
    val_dataloader,
    config,
    data_label=0.0,
):
    """Train the model using the subtraction loss."""

    device, max_epochs = config["device"], config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)
    reduction = config.get("reduction", "mean")

    loss_func = ratio_loss

    if reduction not in ["mean", "sum", None]:
        raise ValueError(f"Invalid reduction: {reduction}")

    ratio_model.to(device)

    num_model.to(device).eval()
    den_model.to(device).eval()

    optimizer = torch.optim.Adam(ratio_model.parameters(), lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    loss = torch.Tensor([0.0])
    acc_metric = BinaryAccuracy().to(device)
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

    for epoch in range(max_epochs):
        # training #
        ratio_model.train()
        train_loss, train_accuracy = [], []
        for X, y, y_lt, w in tqdm(
            train_dataloader, leave=False, desc=f"Epoch {epoch + 1}: training loss={loss.item():.2e}"
        ):
            X, y, y_lt, w = X.to(device), y.to(device), y_lt.to(device), w.to(device)

            # data tight -> numerator
            data_tight_mask = (y == data_label) & (y_lt == 1.0)
            data_tight_idx = torch.argwhere(data_tight_mask).flatten()

            data_tight = X[data_tight_mask]
            data_tight_reweighted = nn_reweight(num_model, data_tight, to_numpy=False).flatten()
            data_tight_w = data_tight_reweighted * w[data_tight_mask]

            w[data_tight_idx] = data_tight_w

            # data loose -> denominator
            data_loose_mask = (y == data_label) & (y_lt == 0.0)
            data_loose_idx = torch.argwhere(data_loose_mask).flatten()

            data_loose = X[data_loose_mask]
            data_loose_reweighted = nn_reweight(den_model, data_loose, to_numpy=False).flatten()
            data_loose_w = data_loose_reweighted * w[data_loose_mask]

            w[data_loose_idx] = data_loose_w

            # numerator (tight) vs denominator (loose) training
            optimizer.zero_grad()

            predictions = ratio_model(X)
            predictions = predictions.flatten()
            loss = loss_func(predictions, y_lt, w, reduction=reduction)

            loss.backward()
            optimizer.step()

            train_accuracy.append(acc_metric(predictions, y_lt).item())
            train_loss.append(loss.item())

        scheduler.step()

        history["train_loss"].append(np.mean(train_loss))
        history["train_accuracy"].append(np.mean(train_accuracy))

        # validation #
        ratio_model.eval()
        val_loss, val_accuracy = [], []
        for X, y, y_lt, w in tqdm(
            val_dataloader, leave=False, desc=f"Epoch {epoch + 1}: validation loss={loss.item():.2e}"
        ):
            X, y, y_lt, w = X.to(device), y.to(device), y_lt.to(device), w.to(device)

            # data tight -> numerator
            data_tight_mask = (y == data_label) & (y_lt == 1.0)
            data_tight_idx = torch.argwhere(data_tight_mask).flatten()

            data_tight = X[data_tight_mask]
            data_tight_reweighted = nn_reweight(num_model, data_tight, to_numpy=False).flatten()
            data_tight_w = data_tight_reweighted * w[data_tight_mask]

            w[data_tight_idx] = data_tight_w

            # data loose -> denominator
            data_loose_mask = (y == data_label) & (y_lt == 0.0)
            data_loose_idx = torch.argwhere(data_loose_mask).flatten()

            data_loose = X[data_loose_mask]
            data_loose_reweighted = nn_reweight(den_model, data_loose, to_numpy=False).flatten()
            data_loose_w = data_loose_reweighted * w[data_loose_mask]

            w[data_loose_idx] = data_loose_w

            # numerator (tight) vs denominator (loose) validation
            with torch.no_grad():
                predictions = ratio_model(X)
                predictions = predictions.flatten()
                loss = loss_func(predictions, y_lt, w, reduction=reduction)

            val_accuracy.append(acc_metric(predictions, y_lt).item())
            val_loss.append(loss.item())

        history["val_loss"].append(np.mean(val_loss))
        history["val_accuracy"].append(np.mean(val_accuracy))

    for key, metric in history.items():
        history[key] = np.array(metric)

    return ratio_model, history
