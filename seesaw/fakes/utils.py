from typing import Any

import numpy as np
import torch

from seesaw.fakes.models.loss import DensityRatio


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
