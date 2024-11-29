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
    """Dataset for keeping features, labels, and weights for training."""

    def __init__(self, X, y, w):
        self.X = torch.tensor(X, dtype=torch.float32)  # features
        self.y = torch.tensor(y, dtype=torch.float32)  # labels
        self.w = torch.tensor(w, dtype=torch.float32)  # weights

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.w[idx]


class NNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, **kwargs):
        super().__init__()
        layers = [input_dim] + [hidden_dim] * num_layers + [1]
        self.model = BasicMLP(layers, act="ReLU", act_out="Sigmoid", **kwargs)

    def forward(self, x):
        return self.model(x)


def subtraction_loss(x, y, w, reduction="mean", eps=1e-7):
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


def ratio_loss(x, y, w, reduction="mean", eps=1e-7):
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


def prepare_data(mc, data, mc_weights, data_weights, config, train_split=0.6, val_split=0.5):
    """
    Prepares training and validation dataloaders.

    Parameters:
    - mc_data: np.ndarray, Monte Carlo data points.
    - data_data: np.ndarray, Real data points.
    - mc_weights: np.ndarray, Monte Carlo weights.
    - data_weights: np.ndarray, Real data weights.
    - config: dict, configuration dictionary.
    - train_split: float, fraction of training data.
    - val_split: float, fraction of validation data.

    Returns:
    - train_dataloader: DataLoader for training set.
    - val_dataloader: DataLoader for validation set.
    - test_dataloader: DataLoader for testing set.
    """

    X = np.concatenate([mc, data])
    y = np.concatenate([np.ones(len(mc)), np.zeros(len(data))])
    w = np.concatenate([-mc_weights, data_weights])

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


def train_model(model, train_dataloader, val_dataloader, loss_func, config):
    device, max_epochs = config["device"], config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)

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
            loss = loss_func(predictions, y, w)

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
                loss = torch.mean(loss_func(predictions, y, w))

            val_accuracy.append(acc_metric(predictions, y).item())
            val_loss.append(loss.item())

        history["val_loss"].append(np.mean(val_loss))
        history["val_accuracy"].append(np.mean(val_accuracy))

    for key, metric in history.items():
        history[key] = np.array(metric)

    return model, history


def nn_reweight(model, events):
    with torch.no_grad():
        f = model(events)
        weights = f / (1.0 - f)

    weights = weights.cpu().numpy()

    return np.squeeze(np.nan_to_num(weights))


def get_reweighted(model, dataloader, device, mc_label=1, data_label=0):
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
