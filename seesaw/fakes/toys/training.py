"""Background estimation on the toy example with NN training."""

import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import BinaryAccuracy
from tqdm import tqdm

from seesaw.utils.helpers import get_splits


class MLPLayer(nn.Module):
    def __init__(self, n_in, n_out, act, batchnorm, act_first, dropout):
        super().__init__()
        self.layer = nn.ModuleList()

        if act is not None:
            self.act_func = getattr(nn, act)
        else:
            self.act_func = None

        if act_first:
            if dropout:
                self.layer.append(nn.Dropout(dropout))

            if self.act_func is not None:
                self.layer.append(self.act_func())

            if batchnorm:
                self.layer.append(nn.BatchNorm1d(n_in))

            self.layer.append(nn.Linear(n_in, n_out))

        else:
            if dropout:
                self.layer.append(nn.Dropout(dropout))

            if batchnorm:
                self.layer.append(nn.BatchNorm1d(n_in))

            if self.act_func is not None:
                self.layer.append(self.act_func())

            self.layer.append(nn.Linear(n_in, n_out))

    def forward(self, x):
        for layer in self.layer:
            x = layer(x)
        return x


class BasicMLP(nn.Module):
    def __init__(self, layers, act="ReLU", act_out=None, batchnorm=False, act_first=False, dropout=None):
        super().__init__()
        # note that act_first does not apply if batchnorm is False
        self.layer_dims = layers
        self.layers = nn.ModuleList()

        self.layers.add_module("input_layer", MLPLayer(layers[0], layers[1], None, False, False, dropout))

        for i in range(1, len(layers) - 2):
            n_in, n_out = layers[i], layers[i + 1]
            layer = MLPLayer(n_in, n_out, act, batchnorm, act_first, dropout)
            self.layers.add_module(f"layer{i}", layer)

        self.layers.add_module("final_layer", MLPLayer(layers[-2], layers[-1], act, batchnorm, act_first, dropout))

        if act_out is not None:
            self.layers.add_module("act_out", getattr(nn, act_out)())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ResMLPBlock(nn.Module):
    def __init__(self, n, act, batchnorm=True, act_first=True, dropout=None, repeats=2):
        super().__init__()

        self.blocks = nn.ModuleList()

        for i in range(repeats):
            block = MLPLayer(n, n, act, batchnorm, act_first, dropout)
            self.blocks.add_module(f"block{i}", block)

    def forward(self, x):
        z = x
        for block in self.blocks:
            x = block(x)
        return x + z


class BasicResMLP(nn.Module):
    def __init__(self, layers, act="ReLU", act_out=None, batchnorm=True, act_first=False, dropout=None, repeats=2):
        """Identity Mappings in Deep Residual Networks: https://arxiv.org/abs/1603.05027"""
        super().__init__()
        self.layers = nn.ModuleList()

        self.layers.add_module("input_layer", nn.Linear(layers[0], layers[1]))

        for i in range(1, len(layers) - 2):
            n_in, n_out = layers[i], layers[i + 1]
            if n_in == n_out:
                layer = ResMLPBlock(
                    n_in, act, batchnorm=batchnorm, act_first=act_first, dropout=dropout, repeats=repeats
                )
                self.layers.add_module(f"layer{i}", layer)
            else:
                logging.warning("Output and input dimensions do not match in ResNet, adding a linear layer!")
                layer = MLPLayer(n_in, n_out, act, batchnorm=batchnorm, act_first=act_first, dropout=dropout)
                self.layers.add_module(f"layer{i}", layer)

        self.layers.add_module("final_layer", MLPLayer(layers[-2], layers[-1], act, batchnorm, act_first, dropout))

        if act_out is not None:
            self.layers.add_module("act_out", getattr(nn, act_out)())

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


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
    def __init__(self, input_dim, hidden_dim, num_layers, act="ReLU", use_residuals=False, **kwargs):
        super().__init__()
        layers = [input_dim] + [hidden_dim] * num_layers + [1]

        if use_residuals:
            self.model = BasicResMLP(layers, act=act, act_out=None, **kwargs)
        else:
            self.model = BasicMLP(layers, act=act, act_out=None, **kwargs)

    def forward(self, x):
        return self.model(x)


def nn_reweight(model, events, use_sigmoid=True, to_numpy=True):
    """Neural network estimated density ratio of the two classes/samples."""
    with torch.no_grad():
        f = model(events)

        if use_sigmoid:
            f = torch.sigmoid(f)

        weights = f / (1.0 - f)

    if to_numpy:
        weights = weights.cpu().numpy()
        return np.nan_to_num(weights).flatten()
    else:
        return weights


def get_num_den_weights(model, X, is_data=True, mc_label=1.0, data_label=0.0, clip=None, **kwargs):
    if mc_label == 1.0 and data_label == 0.0:
        if is_data:
            w = 1.0 - nn_reweight(model, X, **kwargs)
        else:
            w = 1.0 / nn_reweight(model, X, **kwargs) - 1.0

    elif mc_label == 0.0 and data_label == 1.0:
        if is_data:
            w = 1.0 - 1.0 / nn_reweight(model, X, **kwargs)
        else:
            w = nn_reweight(model, X, **kwargs) - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    if clip is not None:
        w[np.abs(w) > clip] = 1.0

    return w


def prepare_subtraction_dataloaders(
    data_X, mc_X, config, mc_label=1.0, data_label=0.0, train_split=0.6, val_split=0.5, random_seed=1
):
    """Prepares training, validation and testing dataloaders for subtraction training."""

    data, mc = data_X[:, 0], mc_X[:, 0]
    data_weights, mc_weights = data_X[:, 1], mc_X[:, 1]

    X = np.concatenate([mc, data])
    y = np.concatenate([mc_label * np.ones(len(mc)), data_label * np.ones(len(data))])

    w = np.concatenate([mc_weights, data_weights])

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

    train_dataloader = DataLoader(train_dataset, shuffle=True, **config)
    val_dataloader = DataLoader(val_dataset, shuffle=False, **config)
    test_dataloader = DataLoader(test_dataset, shuffle=False, **config)

    return train_dataloader, val_dataloader, test_dataloader


def prepare_ratio_dataloaders(X, config, train_split=0.6, val_split=0.5, random_seed=1):
    """Prepares training, validation and testing dataloaders for ratio training."""

    X_data_mc, w, y = X[:, 0], X[:, 1], X[:, 2]

    if random_seed is not None:
        np.random.seed(random_seed)

    train_idx, val_idx, test_idx = get_splits(len(X_data_mc), train_split, val_split, shuffle=True)

    X_train, X_val, X_test = X_data_mc[train_idx], X_data_mc[val_idx], X_data_mc[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    w_train, w_val, w_test = w[train_idx], w[val_idx], w[test_idx]

    logging.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}, Testing samples: {len(X_test)}")

    X_train = X_train.reshape(-1, 1)
    X_val = X_val.reshape(-1, 1)
    X_test = X_test.reshape(-1, 1)

    train_dataset = WeightsDataset(X_train, y_train, w_train)
    val_dataset = WeightsDataset(X_val, y_val, w_val)
    test_dataset = WeightsDataset(X_test, y_test, w_test)

    train_dataloader = DataLoader(train_dataset, shuffle=True, **config)
    val_dataloader = DataLoader(val_dataset, shuffle=False, **config)
    test_dataloader = DataLoader(test_dataset, shuffle=False, **config)

    return train_dataloader, val_dataloader, test_dataloader


def prepare_closure_dataloaders(data_X, mc_X, config, mc_label=1.0, data_label=0.0, include_lt=True):
    data, mc = data_X[:, 0], mc_X[:, 0]
    data_weights, mc_weights = data_X[:, 1], mc_X[:, 1]

    X = np.concatenate([mc, data]).reshape(-1, 1)
    y = np.concatenate([mc_label * np.ones(len(mc)), data_label * np.ones(len(data))])

    if include_lt:
        data_lt_labels, mc_lt_labels = data_X[:, 2], mc_X[:, 2]
        y_lt = np.concatenate([mc_lt_labels, data_lt_labels])

    w = np.concatenate([mc_weights, data_weights])

    if include_lt:
        dataset = LTWeightsDataset(X, y, y_lt, w)
    else:
        dataset = WeightsDataset(X, y, w)

    dataloader = DataLoader(dataset, **config)

    return dataloader


def train_subtraction_model(model, train_dataloader, val_dataloader, config, device):
    """Train the model using the subtraction loss."""

    max_epochs = config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)

    loss_func = nn.BCEWithLogitsLoss(reduction="none")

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
            loss = torch.mean(w * loss_func(predictions, y))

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
                loss = torch.mean(w * loss_func(predictions, y))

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
    device,
    mc_label=1.0,
    data_label=0.0,
    use_data_weights=True,
):
    """Train the model using the subtraction loss."""

    max_epochs = config["max_epochs"]
    lr, weight_decay, gamma = config["lr"], config.get("weight_decay", 1e-8), config.get("gamma", 1.0)

    loss_func = nn.BCEWithLogitsLoss(reduction="none")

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
        for X, y, w in tqdm(train_dataloader, leave=False, desc=f"Epoch {epoch + 1}: training loss={loss.item():.2e}"):
            X, y, w = X.to(device), y.to(device), w.to(device)

            # tight -> numerator
            tight_mask = y == 1.0
            tight_idx = torch.argwhere(tight_mask).flatten()

            tight = X[tight_mask]
            tight_reweighted = get_num_den_weights(
                num_model,
                tight,
                mc_label=mc_label,
                data_label=data_label,
                is_data=use_data_weights,
                to_numpy=False,
            )
            tight_reweighted = tight_reweighted.flatten()
            tight_w = tight_reweighted * w[tight_mask]

            w[tight_idx] = tight_w

            # loose -> denominator
            loose_mask = y == 0.0
            loose_idx = torch.argwhere(loose_mask).flatten()

            loose = X[loose_mask]
            loose_reweighted = get_num_den_weights(
                den_model,
                loose,
                mc_label=mc_label,
                data_label=data_label,
                is_data=use_data_weights,
                to_numpy=False,
            )
            loose_reweighted = loose_reweighted.flatten()
            loose_w = loose_reweighted * w[loose_mask]

            w[loose_idx] = loose_w

            # numerator (tight) vs denominator (loose) training
            optimizer.zero_grad()

            predictions = ratio_model(X)
            predictions = predictions.flatten()
            loss = torch.mean(w * loss_func(predictions, y))

            loss.backward()
            optimizer.step()

            train_accuracy.append(acc_metric(predictions, y).item())
            train_loss.append(loss.item())

        scheduler.step()

        history["train_loss"].append(np.mean(train_loss))
        history["train_accuracy"].append(np.mean(train_accuracy))

        # validation #
        ratio_model.eval()
        val_loss, val_accuracy = [], []
        for X, y, w in tqdm(val_dataloader, leave=False, desc=f"Epoch {epoch + 1}: validation loss={loss.item():.2e}"):
            X, y, w = X.to(device), y.to(device), w.to(device)

            # data tight -> numerator
            tight_mask = y == 1.0
            tight_idx = torch.argwhere(tight_mask).flatten()

            tight = X[tight_mask]
            tight_reweighted = get_num_den_weights(
                num_model,
                tight,
                mc_label=mc_label,
                data_label=data_label,
                is_data=use_data_weights,
                to_numpy=False,
            )
            tight_reweighted = tight_reweighted.flatten()
            tight_w = tight_reweighted * w[tight_mask]

            w[tight_idx] = tight_w

            # data loose -> denominator
            loose_mask = y == 0.0
            loose_idx = torch.argwhere(loose_mask).flatten()

            loose = X[loose_mask]
            loose_reweighted = get_num_den_weights(
                den_model,
                loose,
                mc_label=mc_label,
                data_label=data_label,
                is_data=use_data_weights,
                to_numpy=False,
            )
            loose_reweighted = loose_reweighted.flatten()
            loose_w = loose_reweighted * w[loose_mask]

            w[loose_idx] = loose_w

            # numerator (tight) vs denominator (loose) validation
            with torch.no_grad():
                predictions = ratio_model(X)
                predictions = predictions.flatten()
                loss = torch.mean(w * loss_func(predictions, y))

            val_accuracy.append(acc_metric(predictions, y).item())
            val_loss.append(loss.item())

        history["val_loss"].append(np.mean(val_loss))
        history["val_accuracy"].append(np.mean(val_accuracy))

    for key, metric in history.items():
        history[key] = np.array(metric)

    return ratio_model, history
