import json
import logging
from typing import Any

import h5py
import numpy as np
import torch
from hydra import compose, initialize
from omegaconf import DictConfig, ListConfig
from sklearn.model_selection import train_test_split

from seesaw.fakes.models.loss import DensityRatio

ColumnSelection = tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]


def get_hdf5_metadata(hdf5_file_path: str) -> dict[str, Any]:
    with h5py.File(hdf5_file_path, "r") as f:
        metadata = json.loads(f["metadata"][()])
    return metadata


def get_hdf5_columns(hdf5_file_path: str) -> tuple[list[str], list[str]]:
    metadata = get_hdf5_metadata(hdf5_file_path)
    return metadata["data_columns"], metadata["mc_columns"]


def get_column_selection(
    hdf5_file_path: str,
    column_names: list[str] | ListConfig | None,
    categ_columns: list[str] | ListConfig | None = None,
    offset_for_scaler: bool = False,
) -> ColumnSelection:

    data_columns, mc_columns = get_hdf5_columns(hdf5_file_path)

    if len(mc_columns) != len(data_columns):
        raise ValueError("Number of data and mc piles do not match!")
    else:
        hdf5_columns = data_columns

    if column_names is None:
        column_names = hdf5_columns

    # indices of columns to select from all saved hdf5 columns
    column_idx = np.sort(np.array([hdf5_columns.index(c) for c in column_names]))
    all_columns = [hdf5_columns[i] for i in column_idx]

    used_columns = []
    for column_name in all_columns:
        # skip type and weights columns because they are not used in X
        if column_name.endswith("_type") or column_name == "weights":
            continue

        used_columns.append(column_name)

    if categ_columns is None:
        return all_columns, used_columns, column_idx, np.array([]), np.arange(len(used_columns) - 2)

    # indices of categorical and numerical columns
    categ_column_idx, numer_column_idx = [], []
    for i, column_name in enumerate(used_columns):
        if column_name in categ_columns:
            categ_column_idx.append(i)
        else:
            numer_column_idx.append(i)

    if not offset_for_scaler:
        return all_columns, used_columns, column_idx, np.array(categ_column_idx), np.array(numer_column_idx)

    # scaler always starts with categorical columns
    offset_used_columns = [used_columns[i] for i in categ_column_idx + numer_column_idx]

    offset_categ_column_idx = np.arange(len(categ_column_idx))
    offset_numer_column_idx = np.arange(len(categ_column_idx), len(categ_column_idx) + len(numer_column_idx))

    return all_columns, offset_used_columns, column_idx, offset_categ_column_idx, offset_numer_column_idx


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
    shuffle: bool = True,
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
    if shuffle:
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


def nn_reweight(
    model: torch.nn.Module,
    X: torch.Tensor,
    density_ratio: DensityRatio,
    return_f: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:

    with torch.no_grad():
        f = model(X)
        r = density_ratio(f)

    if return_f:
        return r, f
    else:
        return r


def get_num_den_weights(
    model: torch.nn.Module,
    X: torch.Tensor,
    reports: dict[str, Any],
    density_ratio: DensityRatio,
    is_data: bool = True,
    return_intermediate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor:

    data_label, mc_label = reports["data_label"], reports["mc_label"]

    if return_intermediate:
        r, f = nn_reweight(model, X, density_ratio, return_f=True)
    else:
        r = nn_reweight(model, X, density_ratio, return_f=False)

    if mc_label == 1 and data_label == 0:
        if is_data:
            w = 1.0 - r
        else:
            w = 1.0 / r - 1.0

    elif mc_label == 0 and data_label == 1:
        if is_data:
            w = 1.0 - 1.0 / r
        else:
            w = r - 1.0

    else:
        raise ValueError(f"Invalid labels: mc_label={mc_label}, data_label={data_label}")

    if return_intermediate:
        return w, r, f
    else:
        return w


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


def get_hydra_config(config_path="config/ml_config", overrides: list[str] | None = None) -> DictConfig:
    with initialize(config_path, version_base=None):
        config = compose(config_name="training_config", overrides=overrides)

    return config
