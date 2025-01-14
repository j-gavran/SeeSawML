import logging
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split


def handle_fakes_dataset(
    data: np.ndarray | None,
    mc: np.ndarray | None,
    use_data: bool,
    use_mc: bool,
    use_loose: bool,
    use_tight: bool,
    data_label: int,
    mc_label: int,
    type_idx: int,
    weight_idx: int,
    rescale_column_values: np.ndarray | None = None,
    tight_label: int = 0,
    loose_label: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    # handle data and mc combinations
    if use_data and use_mc:
        if data is None or mc is None:
            raise RuntimeError("Data or MC is None!")

        data, mc = data.astype(np.float32), mc.astype(np.float32)

        X = np.concatenate([data, mc], axis=0)
        y_data, y_mc = np.full(len(data), data_label, dtype=np.float32), np.full(len(mc), mc_label, dtype=np.float32)
        y = np.concatenate([y_data, y_mc], axis=0)

    elif use_data and not use_mc:
        if data is None:
            raise RuntimeError("Data is None!")

        data = data.astype(np.float32)

        X = data
        y = np.full(len(data), data_label, dtype=np.float32)

    elif not use_data and use_mc:
        if mc is None:
            raise RuntimeError("MC is None!")

        mc = mc.astype(np.float32)

        X = mc
        y = np.full(len(mc), mc_label, dtype=np.float32)

    else:
        raise ValueError("Need one or both of data or mc!")

    # rescale all column values by user defined float values
    if rescale_column_values is not None:
        X = X * rescale_column_values.astype(np.float32)

    # handle loose and tight combinations
    if use_loose and use_tight:
        y_lt = X[:, type_idx]
        y_lt[y_lt == tight_label] = 1  # tight
        y_lt[y_lt == loose_label] = 0  # loose

    elif use_loose and not use_tight:
        loose_idx = np.where(X[:, type_idx] == loose_label)[0]
        X = X[loose_idx]
        y = y[loose_idx]
        y_lt = np.zeros(len(loose_idx), dtype=np.float32)

    elif not use_loose and use_tight:
        tight_idx = np.where(X[:, type_idx] == tight_label)[0]
        X = X[tight_idx]
        y = y[tight_idx]
        y_lt = np.ones(len(tight_idx), dtype=np.float32)

    else:
        raise ValueError("Need one or both of loose or tight!")

    # get weights
    w = X[:, weight_idx]

    # remove weight and type columns
    X = np.delete(X, [weight_idx, type_idx], axis=1)

    # shuffle
    shuffle_idx = np.random.permutation(len(y))
    X, y = X[shuffle_idx], y[shuffle_idx]
    w, y_lt = w[shuffle_idx], y_lt[shuffle_idx]

    return X, y, w, y_lt


def get_splits(
    n_data: int,
    train_split: float,
    val_split: float,
    shuffle: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list] | tuple[np.ndarray, list, list]:

    idx = np.arange(n_data)

    if train_split == 1.0:
        if shuffle:
            np.random.shuffle(idx)
        return idx, [], []

    remaining, train_idx = train_test_split(idx, test_size=train_split, shuffle=shuffle)

    if val_split is None:
        return train_idx, remaining, []
    else:
        test_idx, val_idx = train_test_split(idx[remaining], test_size=val_split, shuffle=shuffle)

    return train_idx, val_idx, test_idx


def get_log_binning(x_min, x_max, nbins):
    return np.logspace(np.log(x_min), np.log(x_max), nbins, base=np.e)


def to_cpu_numpy(*tensors: torch.Tensor) -> list[np.ndarray]:
    cpu_numpy_tensors = []
    for tensor in tensors:
        cpu_numpy_tensors.append(tensor.cpu().numpy())

    return cpu_numpy_tensors


@torch.no_grad()
def classifier_density(
    model: torch.nn.Module, X: torch.Tensor, reports: dict[str, Any], use_exp: bool = False
) -> torch.Tensor:

    f = model(X, reports)

    if use_exp:
        density = torch.exp(f)
    else:
        f = torch.sigmoid(f)
        density = f / (1.0 - f)

    return density


def nn_reweight(
    model: torch.nn.Module, X: torch.Tensor, reports: dict[str, Any], use_exp: bool = False
) -> torch.Tensor:

    weights = classifier_density(model, X, reports, use_exp)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    return weights


def get_num_den_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    reports: dict[str, Any],
    is_data: bool = True,
    use_exp: bool = False,
) -> torch.Tensor:

    data_label, mc_label = reports["data_label"], reports["mc_label"]

    if mc_label == 1 and data_label == 0:
        if is_data:
            w = 1.0 - nn_reweight(model, X, reports, use_exp)
        else:
            w = 1.0 / nn_reweight(model, X, reports, use_exp) - 1.0

    elif mc_label == 0 and data_label == 1:
        if is_data:
            w = 1.0 - 1.0 / nn_reweight(model, X, reports, use_exp)
        else:
            w = nn_reweight(model, X, reports, use_exp) - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    return w


def softabs(x):
    """https://stackoverflow.com/questions/49982438/how-to-restrict-the-output-of-neural-network-to-be-positive-in-python-keras"""
    return torch.where(torch.abs(x) < 1, 0.5 * torch.pow(x, 2.0), torch.abs(x) - 0.5)


class InvalidConfigError(Exception):
    def __init__(self, message: str = "Invalid configuration!", errors: dict | None = None):
        super().__init__(message)
        self.errors = errors

    def __str__(self):
        base_message = super().__str__()

        if self.errors:
            detailed_errors = "\n".join(f"{key}: {value}" for key, value in self.errors.items())
            return f"{base_message}\nDetails:\n{detailed_errors}"

        return base_message


def reset_loggers() -> None:
    logger = logging.getLogger()

    while logger.hasHandlers():
        logger.removeHandler(logger.handlers[0])
